"""Render a hand-built Minecraft-style block world from any camera pose, and record what the video saw of it.

python blockworld.py RUN --world WORLD.npz --poses POSES.npz [--trust ground sky]
  RUN/scene.npz  the video's frames and camera track, from scene.py
  WORLD.npz      the block world: blocks (X, Y, Z) uint8 block types (0 is air), origin (3,) the world
                 coordinates of the low corner of blocks[0, 0, 0], tex (types, 3, 16, 16, 3) uint8 textures
                 (faces top, side, bottom), hfov (the video's horizontal field of view in degrees), and
                 optionally ground (X, Z), the block a player stands on in each column
  POSES.npz      poses (N, 5): the video's camera pose (x, y, z, pitch, yaw) in that world, one per frame of
                 scene.npz

Rays are cast from every 4th video pose. For every block face, the world remembers whether the video saw it,
and for every direction, whether the video saw sky there. A rendered pixel is "known" when it shows a seen
face or seen sky. Everything else (back sides, unseen ground, the void past the edge of the world) is
"unknown", for WorldMem to fill. --trust ground and --trust sky count all of the ground's top and all open sky as
seen, so the world as built draws them and WorldMem fills only the buildings and trees the video never showed.

Outputs in RUN: world.npz (the world with faces, sky_share and ground), world.json (block counts),
replay.npz / replay.mp4 (the world rendered at evenly spaced video poses, with known masks: WorldMem's
anchors in novel_rollout.py) and replay.jpg (video frames against the replay).
"""
import argparse
import io
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from camera import intrinsics, world_from_camera

W, H = 640, 360
EYE_HEIGHT = 1.62
SKY_TOP = np.array([152, 189, 251], np.float32)
SKY_HORIZON = np.array([178, 208, 252], np.float32)
FOG_START, FOG_END, FOG_MAX = 40.0, 110.0, 0.8

# ----------------------------------------------------------------------------------------------- textures


def _noise(base, amp, seed):
    r = np.random.RandomState(seed)
    return np.clip(np.array(base, np.float32)[None, None] * (1 + (r.rand(16, 16, 1) - 0.5) * 2 * amp), 0, 255)


def _pick(colors, probs, seed):
    r = np.random.RandomState(seed)
    return np.array(colors, np.float32)[r.choice(len(colors), size=(16, 16), p=probs)]


def _grass_top(tint):
    return _pick([[0.72], [0.80], [0.88], [0.97], [1.06]], [.14, .24, .30, .22, .10], 1) * tint


def _dirt():
    return _pick([[104, 75, 51], [92, 65, 44], [118, 85, 58], [74, 52, 34], [98, 96, 94]], [.38, .26, .18, .14, .04], 2)


def _grass_side(tint):
    side, top = _dirt(), _grass_top(tint)
    depth = np.random.RandomState(3).choice([2, 3, 3, 4, 5], size=16)
    for x in range(16):
        side[:depth[x], x] = top[:depth[x], x] * 0.95
    return side


def _gravel():
    r = np.random.RandomState(4)
    colors = np.array([[136, 131, 130], [118, 113, 112], [100, 96, 95], [128, 116, 110], [84, 81, 82],
                       [150, 146, 144]], np.float32)
    idx = r.choice(6, size=(16, 16), p=[.26, .26, .18, .12, .08, .10])
    for _ in range(40):
        y, x = r.randint(0, 16, 2)
        idx[y, (x + 1) % 16] = idx[y, x]
    return colors[idx]


def _cobble(scale=1.0, seed=5):
    r = np.random.RandomState(seed)
    centers = r.rand(9, 2) * 16
    yy, xx = np.mgrid[0:16, 0:16] + 0.5
    dist = []
    for cy, cx in centers:
        dy = np.abs(yy - cy)
        dx = np.abs(xx - cx)
        dist.append(np.maximum(np.minimum(dy, 16 - dy) * 1.25, np.minimum(dx, 16 - dx)))
    dist = np.array(dist)
    order = np.sort(dist, axis=0)
    shade = np.array([126, 110, 138, 118, 132, 104, 122, 140, 114], np.float32)[np.argmin(dist, 0)]
    shade = shade + (r.rand(16, 16) - 0.5) * 14
    edge = order[1] - order[0] < 1.1
    shade[edge] = 66 + r.rand(edge.sum()) * 14
    return np.clip(np.repeat(shade[..., None], 3, 2) * scale, 0, 255)


def _stone_bricks(base=120, seed=7):
    t = _noise([base] * 3, 0.05, seed)
    for y0, offset in ((0, 0), (8, 8)):
        t[y0] *= 1.12
        t[y0 + 7] *= 0.68
        t[y0:y0 + 8, (offset + 7) % 16] *= 0.68
        t[y0:y0 + 7, (offset + 8) % 16] *= 1.1
    return np.clip(t, 0, 255)


def _smooth(base, amp, seed, edge=0.93):
    t = _noise(base, amp, seed)
    t[15] *= edge
    t[:, 15] *= edge
    return np.clip(t, 0, 255)


def _log(base, seed):
    t = _noise(base, 0.03, seed)
    r = np.random.RandomState(seed)
    for x in range(16):
        t[:, x] *= r.choice([0.82, 0.92, 1.0, 1.08])
    for _ in range(10):
        y, x = r.randint(0, 14), r.randint(0, 16)
        t[y:y + 3, x] *= 0.75
    return np.clip(t, 0, 255)


def _leaves(tint, seed=20):
    r = np.random.RandomState(seed)
    idx = r.choice(5, size=(16, 16), p=[.24, .18, .24, .22, .12])
    for _ in range(60):
        y, x = r.randint(0, 16, 2)
        idx[(y + 1) % 16, (x + 1) % 16] = idx[y, x]
    return np.array([0.10, 0.24, 0.46, 0.66, 0.84], np.float32)[idx][..., None] * tint


def _planks(base=(162, 130, 78), seed=9):
    t = _noise(base, 0.05, seed)
    for y in (3, 7, 11, 15):
        t[y] *= 0.72
    r = np.random.RandomState(seed)
    for row in range(4):
        t[row * 4:row * 4 + 3, r.randint(0, 16)] *= 0.8
    return np.clip(t, 0, 255)


def _glass(frame=(200, 204, 206), glass=(120, 168, 210), seed=12):
    t = _noise(glass, 0.04, seed)
    t[:1] = t[-1:] = frame
    t[:, :1] = t[:, -1:] = frame
    for i in range(2, 6):
        t[i, 7 - i + 1] = np.minimum(np.array(glass) + 40, 255)
    return t


GRASS_TINT = np.array([96, 130, 54], np.float32)
LEAF_TINT = np.array([84, 122, 36], np.float32)
# Minecraft concrete colors, for saturated colors that no natural block matches.
CONCRETE = {"red": (142, 33, 33), "orange": (224, 97, 1), "yellow": (241, 175, 21), "lime": (94, 169, 24),
            "cyan": (21, 119, 136), "light_blue": (36, 137, 199), "blue": (45, 47, 143), "purple": (100, 32, 156),
            "magenta": (169, 48, 159), "pink": (214, 101, 143), "brown": (96, 60, 32)}
BLOCKS = (["air", "grass", "dirt", "gravel", "cobblestone", "smooth_stone", "stone_bricks", "quartz", "sand",
           "oak_log", "oak_leaves", "planks", "water", "glass"] + [f"{c}_concrete" for c in CONCRETE])
ID = {name: i for i, name in enumerate(BLOCKS)}


def textures(grass_tint=GRASS_TINT, leaf_tint=LEAF_TINT):
    """(blocks, face, 16, 16, 3) uint8 with faces top, side, bottom."""
    tex = np.zeros((len(BLOCKS), 3, 16, 16, 3), np.float32)

    def put(name, side, top=None, bottom=None):
        tex[ID[name], 1] = side
        tex[ID[name], 0] = side if top is None else top
        tex[ID[name], 2] = tex[ID[name], 0] if bottom is None else bottom

    put("grass", _grass_side(grass_tint), _grass_top(grass_tint), _dirt())
    put("dirt", _dirt())
    put("gravel", _gravel())
    put("cobblestone", _cobble())
    put("smooth_stone", _smooth([160, 160, 158], 0.04, 25))
    put("stone_bricks", _stone_bricks())
    put("quartz", _smooth([222, 220, 214], 0.025, 8))
    put("sand", _noise([219, 207, 163], 0.05, 10))
    put("oak_log", _log([92, 72, 44], 14), _noise([150, 122, 74], 0.08, 15))
    put("oak_leaves", _leaves(leaf_tint))
    put("planks", _planks())
    put("water", _noise([63, 104, 196], 0.06, 11))
    put("glass", _glass())
    for i, color in enumerate(CONCRETE.values()):
        put(f"{list(CONCRETE)[i]}_concrete", _smooth(color, 0.03, 40 + i, edge=0.96))
    return np.clip(tex, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------------- geometry


def unit_rays(K, height, width, step=1):
    vs, us = np.mgrid[step // 2:height:step, step // 2:width:step]
    rays = np.stack([(us + 0.5 - K[0, 2]) / K[0, 0], (vs + 0.5 - K[1, 2]) / K[1, 1], np.ones(us.shape)], -1)
    return rays.astype(np.float32), vs, us


def surface_normals(points):
    """Unit normals (h, w, 3) facing the camera, from a camera-space point image (h, w, 3)."""
    du = np.zeros_like(points)
    dv = np.zeros_like(points)
    du[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dv[1:-1] = points[2:] - points[:-2]
    du, dv = cv2.blur(du, (5, 5)), cv2.blur(dv, (5, 5))
    normal = np.cross(dv, du)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    flip = (normal * points).sum(-1) > 0
    normal[flip] *= -1
    return normal


# -------------------------------------------------------------------------------------------- rendering


def _cast(blocks, faces, origin, d, inside):
    """Step rays (origin in grid units, directions d) through the grid. Returns the ray parameter of the first
    solid block (inf if none), its type, the axis of the face hit and whether an input camera saw that face."""
    n = len(d)
    dims = np.array(blocks.shape)
    inv = 1.0 / np.where(d == 0, 1e-12, d)
    # Rays from a camera outside the grid start where they enter it.
    t_low = np.minimum((0 - origin) * inv, (dims - origin) * inv)
    t_high = np.maximum((0 - origin) * inv, (dims - origin) * inv)
    t_enter, t_exit = np.maximum(t_low.max(1), 0), t_high.min(1)
    idx = np.flatnonzero(t_enter < t_exit)
    d, inv, t_in, ax_in = d[idx], inv[idx], t_enter[idx], np.argmax(t_low[idx], 1).astype(np.int8)
    cell = np.clip(np.floor(origin + d * (t_in + 1e-6)[:, None]).astype(np.int32), 0, dims - 1)
    step = np.sign(d).astype(np.int32)
    tdelta = np.abs(inv)
    tmax = ((cell + (step > 0)) - origin) * inv
    tmax[d == 0] = np.inf
    hit_t = np.full(n, np.inf)
    hit_b = np.zeros(n, np.uint8)
    hit_ax = np.zeros(n, np.int8)
    hit_known = np.zeros(n, bool)
    check = not inside  # a camera inside the grid does not see the block it stands in
    for _ in range(int(dims.sum()) + 2):
        if idx.size == 0:
            break
        solid = np.zeros(len(idx), bool)
        if check:
            b = blocks[cell[:, 0], cell[:, 1], cell[:, 2]]
            solid = b > 0
            if solid.any():
                r = np.flatnonzero(solid)
                ax = ax_in[r]
                # The ray came in through the -axis face when it moves along +axis.
                bit = 2 * ax.astype(np.int32) + (step[r, ax] < 0)
                known = (faces[cell[r, 0], cell[r, 1], cell[r, 2]] >> bit) & 1
                hit_t[idx[r]], hit_b[idx[r]], hit_ax[idx[r]], hit_known[idx[r]] = t_in[r], b[r], ax, known.astype(bool)
        check = True
        rows = np.arange(len(idx))
        ax = np.argmin(tmax, 1)
        t_in = tmax[rows, ax]
        cell[rows, ax] += step[rows, ax]
        tmax[rows, ax] += tdelta[rows, ax]
        ax_in = ax.astype(np.int8)
        keep = ~solid & np.all((cell >= 0) & (cell < dims), 1)
        idx, cell, step, tdelta, tmax, t_in, ax_in = (a[keep] for a in (idx, cell, step, tdelta, tmax, t_in, ax_in))
    return hit_t, hit_b, hit_ax, hit_known


def render(world, pose, hfov=None, ss=2, width=W, height=H, band=64):
    """Ray-cast the world from pose (x, y, z, pitch, yaw). Returns RGB (h, w, 3) uint8, a known mask (h, w)
    and the distance to the first block (inf where the ray left the world). Rays are cast `band` rows at a
    time to keep memory small."""
    blocks, faces, tex = world["blocks"], world["faces"], world["tex"]
    hfov = world["hfov"] if hfov is None else hfov
    w, h = width * ss, height * ss
    K = intrinsics(w, h, hfov)
    rotation = world_from_camera(pose)
    origin = np.asarray(pose[:3], np.float64) - world["origin"]
    inside = bool(np.all((origin >= 0) & (origin < np.array(blocks.shape))))
    image = np.zeros((h, w, 3), np.uint8)
    known = np.zeros((h, w), bool)
    depth = np.full((h, w), np.inf, np.float32)
    us = (np.arange(w) + 0.5 - K[0, 2]) / K[0, 0]
    for top in range(0, h, band):
        vs = (np.arange(top, min(top + band, h)) + 0.5 - K[1, 2]) / K[1, 1]
        uu, vv = np.meshgrid(us, vs)
        d = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], 1) @ rotation.T
        hit_t, hit_b, hit_ax, hit_known = _cast(blocks, faces, origin, d, inside)
        norm = np.linalg.norm(d, axis=1)
        elevation = d[:, 1] / norm
        k = np.clip(elevation / 0.62, 0, 1)[:, None]
        color = SKY_HORIZON * (1 - k) + SKY_TOP * k
        hit = np.isfinite(hit_t)
        dh = d[hit]
        p = origin + dh * hit_t[hit, None]
        frac = p - np.floor(p)
        ax = hit_ax[hit]
        u = np.where(ax == 0, frac[:, 2], frac[:, 0])
        v = np.where(ax == 1, frac[:, 2], 1.0 - frac[:, 1])
        ui = np.clip((u * 16).astype(int), 0, 15)
        vi = np.clip((v * 16).astype(int), 0, 15)
        face = np.where(ax == 1, np.where(dh[:, 1] < 0, 0, 2), 1)
        shade = np.where(ax == 1, np.where(dh[:, 1] < 0, 1.0, 0.5), np.where(ax == 2, 0.8, 0.6))
        distance = hit_t[hit] * norm[hit]
        fog = np.clip((distance - FOG_START) / (FOG_END - FOG_START), 0, 1)[:, None] * FOG_MAX
        color[hit] = tex[hit_b[hit], face, vi, ui].astype(np.float32) * shade[:, None] * (1 - fog) + SKY_HORIZON * fog
        # Known: a seen block face, or a direction in which the video mostly saw sky.
        seen = hit_known
        gone = ~hit
        elev_bin = np.clip(np.degrees(np.arcsin(np.clip(elevation[gone], -1, 1))) + 90, 0, 179.99).astype(int)
        yaw_bin = (np.degrees(np.arctan2(d[gone, 0], d[gone, 2])) % 360).astype(int) % 360
        seen[gone] = world["sky_share"][elev_bin, yaw_bin] >= 0.5
        rows = slice(top, top + len(vs))
        image[rows] = np.clip(color, 0, 255).reshape(len(vs), w, 3).astype(np.uint8)
        known[rows] = seen.reshape(len(vs), w)
        depth[rows][hit.reshape(len(vs), w)] = distance
    if ss != 1:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        known = cv2.resize(known.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) >= 0.5
        depth = depth[ss // 2::ss, ss // 2::ss]
    return image, known, depth

# ------------------------------------------------------------------------------------------------- HUD


def find_hud():
    """The default HUD source: a WorldMem training frame from data/minecraft, if prepare_data.py fetched it."""
    matches = sorted(Path("data/minecraft").glob("*/plains_0/000010/0017.jpg"))
    return matches[0] if matches else None


def load_hud(path):
    """HUD layers (rgb, alpha, darken) at 640x360 from an RGBA overlay (alpha marks the HUD) or from a
    WorldMem gameplay frame (hand, hearts, hunger, XP and hotbar are cut out of it)."""
    if path is None:
        return None
    image = Image.open(path)
    if image.mode == "RGBA":
        rgba = np.asarray(image.resize((W, H), Image.NEAREST)).astype(np.float32)
        return rgba[..., :3], rgba[..., 3:] / 255, np.zeros((H, W), bool)
    ref = np.asarray(image.convert("RGB").resize((W, H))).astype(np.float32)
    r, g, b = ref[..., 0], ref[..., 1], ref[..., 2]
    hand = (r > g + 14) & (r > b + 20) & (r > 95)
    region = np.zeros((H, W), bool)
    region[244:, 440:590] = True
    mask = cv2.morphologyEx((hand & region).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 1:
        mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)
    green = (g > r + 8) & (g > b + 8)
    saturation = ref.max(2) - ref.min(2)
    bars = np.zeros((H, W), bool)
    bars[319:331, 226:414] = ~green[319:331, 226:414]  # hearts and hunger
    bars[331:337, 229:412] = True  # experience bar
    hotbar = np.zeros((H, W), bool)
    hotbar[338:360, 229:412] = True
    frame = hotbar & (saturation < 26) & ~green
    alpha = np.maximum(alpha, (bars | frame).astype(np.float32))
    return ref, alpha[..., None], hotbar & ~frame


def apply_hud(image, hud, known=None):
    """Composite the HUD and crosshair over a frame; HUD pixels become known."""
    if hud is None:
        return image, known
    ref, alpha, darken = hud
    out = image.astype(np.float32)
    out[darken] *= 0.55
    out = out * (1 - alpha) + ref * alpha
    cy, cx = H // 2, W // 2
    out[cy - 4:cy + 5, cx] = 255 - out[cy - 4:cy + 5, cx] * 0.5
    out[cy, cx - 4:cx + 5] = 255 - out[cy, cx - 4:cx + 5] * 0.5
    if known is not None:
        known = known | (alpha[..., 0] > 0.5) | darken
    return np.clip(out, 0, 255).astype(np.uint8), known


def jpeg(image, quality=93):
    """A light JPEG round trip, like WorldMem's training frames."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))

# -------------------------------------------------------------------------------------- batch rendering

_WORKER = {}


def _init(world, hud, ss):
    _WORKER.update(world=world, hud=hud, ss=ss)


def _job(pose):
    image, known, depth = render(_WORKER["world"], pose, ss=_WORKER["ss"])
    image, known = apply_hud(image, _WORKER["hud"], known)
    return jpeg(image), known, depth


def render_many(world, poses, hud=None, ss=2, workers=None, log=print):
    """Render many poses in parallel. Returns frames (N, H, W, 3), known (N, H, W) and depth (N, H, W)."""
    workers = workers or max(1, min(4, (os.cpu_count() or 2) - 1))
    out = [None] * len(poses)
    with Pool(workers, initializer=_init, initargs=(world, hud, ss)) as pool:
        for i, result in enumerate(pool.imap(_job, [np.asarray(p, np.float64) for p in poses], chunksize=2)):
            out[i] = result
            if (i + 1) % 25 == 0 or i + 1 == len(poses):
                log(f"Rendered {i + 1}/{len(poses)} frames")
    frames, known, depth = zip(*out)
    return np.stack(frames), np.stack(known), np.stack(depth)


def stand(world, poses, smooth=5):
    """Put each camera's eye EYE_HEIGHT above the top of the ground block under it, as a Minecraft player
    stands, smoothed over `smooth` frames so a one-block step is not a jump."""
    poses = np.array(poses, np.float32)
    ground, origin = world["ground"], world["origin"]
    x = np.clip(np.floor(poses[:, 0] - origin[0]).astype(int), 0, ground.shape[0] - 1)
    z = np.clip(np.floor(poses[:, 2] - origin[2]).astype(int), 0, ground.shape[1] - 1)
    eye = origin[1] + ground[x, z] + 1 + EYE_HEIGHT
    if smooth > 1 and len(eye) > 1:
        eye = np.convolve(np.pad(eye, smooth // 2, mode="edge"), np.ones(smooth) / smooth, mode="valid")
    poses[:, 1] = eye
    return poses


def ground_map(blocks):
    """Per column, the lowest solid block with two free blocks above it (where a player could stand), or the
    highest solid block if there is none; -1 for empty columns."""
    solid = blocks > 0
    free = ~solid
    above = np.zeros_like(solid)
    above[:, :-2] = free[:, 1:-1] & free[:, 2:]
    standable = solid & above
    first = np.argmax(standable, axis=1)
    top = blocks.shape[1] - 1 - np.argmax(solid[:, ::-1], axis=1)
    ground = np.where(standable.any(1), first, top)
    return np.where(solid.any(1), ground, -1).astype(np.int16)


def finish_world(world, poses, size=(320, 180), every=4, log=print):
    """Mark what the input video saw in a world built some other way (by hand, for instance): cast rays from
    every `every`-th input pose and record the block faces they hit and the share of sky in each direction.
    Fills in world["faces"], world["sky_share"] and, if missing, world["ground"]."""
    blocks = world["blocks"]
    dims = np.array(blocks.shape)
    faces = np.zeros(blocks.shape, np.uint8)
    sky_views = np.zeros((180, 360))
    all_views = np.zeros((180, 360))
    width, height = size
    K = intrinsics(width, height, world["hfov"])
    us, vs = np.meshgrid((np.arange(width) + 0.5 - K[0, 2]) / K[0, 0], (np.arange(height) + 0.5 - K[1, 2]) / K[1, 1])
    rays = np.stack([us.ravel(), vs.ravel(), np.ones(us.size)], 1)
    for pose in poses[::every]:
        d = rays @ world_from_camera(pose).T
        origin = np.asarray(pose[:3], np.float64) - world["origin"]
        inside = bool(np.all((origin >= 0) & (origin < dims)))
        hit_t, _, hit_ax, _ = _cast(blocks, faces, origin, d, inside)
        hit = np.isfinite(hit_t)
        ax = hit_ax[hit].astype(np.int64)
        point = origin + d[hit] * (hit_t[hit] + 1e-4)[:, None]  # just inside the block that was hit
        cell = np.clip(np.floor(point).astype(np.int64), 0, dims - 1)
        bit = (1 << (2 * ax + (d[hit][np.arange(len(ax)), ax] < 0))).astype(np.uint8)
        np.bitwise_or.at(faces, (cell[:, 0], cell[:, 1], cell[:, 2]), bit)
        unit = d / np.linalg.norm(d, axis=1, keepdims=True)
        elevation = np.clip(np.degrees(np.arcsin(np.clip(unit[:, 1], -1, 1))) + 90, 0, 179.99).astype(int)
        yaw = (np.degrees(np.arctan2(unit[:, 0], unit[:, 2])) % 360).astype(int) % 360
        np.add.at(all_views, (elevation, yaw), 1)
        np.add.at(sky_views, (elevation, yaw), ~hit)
    with np.errstate(invalid="ignore", divide="ignore"):
        world["sky_share"] = extend_sky((sky_views / all_views).astype(np.float32))
    world["faces"] = faces
    if "ground" not in world:
        world["ground"] = ground_map(blocks)
    log(f"The input poses saw {np.count_nonzero(faces):,} of {np.count_nonzero(blocks):,} blocks")
    return world


def trust(world, parts):
    """Count parts of the world as seen even where the video never saw them, so they are drawn from the world as
    built instead of being left for WorldMem to paint. "ground": the top face of the standable surface in each
    column (paving, grass, and the tops of planters and benches). "sky": every direction at or above the horizon in
    which no block is hit. Below the horizon, a ray that hits nothing looks into the void past the edge of the
    world, which stays unknown."""
    if "ground" in parts:
        ground = world["ground"]
        x, z = np.nonzero(ground >= 0)
        world["faces"][x, ground[x, z], z] |= np.uint8(1 << 3)  # bit 2 * axis + 1 for axis y: the face seen from above
    if "sky" in parts:
        share = world["sky_share"]
        share[share.shape[0] // 2:] = 1  # rows are elevation + 90 degrees: the horizon and up
    return world


def extend_sky(sky_share):
    """Sky continues upward: in each yaw column, directions above the highest one the video saw take that one's
    sky share (a video that saw sky at 20 degrees up also knows what is at 60 degrees up)."""
    share = sky_share.copy()
    seen = np.isfinite(share)
    for yaw in np.flatnonzero(seen.any(0)):
        top = np.flatnonzero(seen[:, yaw])[-1]
        share[top + 1:, yaw] = share[top, yaw]
    return share


def free(world, position):
    """Whether a player with its eye at `position` fits: the two blocks of its body are air."""
    blocks, origin = world["blocks"], world["origin"]
    x, z = int(np.floor(position[0] - origin[0])), int(np.floor(position[2] - origin[2]))
    if not (0 <= x < blocks.shape[0] and 0 <= z < blocks.shape[2]):
        return True
    feet = int(np.floor(position[1] - EYE_HEIGHT + 0.3 - origin[1]))  # tolerates eyes 1.4 to 1.7 above the ground
    cells = [y for y in (feet, feet + 1) if 0 <= y < blocks.shape[1]]
    return all(blocks[x, y, z] == 0 for y in cells)


def load_world(path):
    data = np.load(path)
    world = {k: data[k] for k in ("blocks", "faces", "origin", "sky_share", "ground", "tex")}
    world["sky_share"] = extend_sky(world["sky_share"])
    world["hfov"] = float(data["hfov"])
    return world


def sheet(rows, names, picks, size=(320, 180), numbers=None):
    """A contact sheet: one row per frame sequence, one column per picked frame, labeled with `numbers`
    (default: the picked indices)."""
    numbers = list(picks) if numbers is None else list(numbers)
    lines = []
    for frames, name in zip(rows, names):
        tiles = []
        for t, number in zip(picks, numbers):
            tile = np.ascontiguousarray(cv2.resize(frames[t], size, interpolation=cv2.INTER_AREA))
            text = f"{name} {number}"
            cv2.putText(tile, text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(tile, text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        lines.append(np.concatenate(tiles, 1))
    return np.concatenate(lines, 0)


def load_poses(path):
    """Camera poses (N, 5) from an .npy file or an .npz file with a `poses` array."""
    data = np.load(path)
    return np.asarray(data["poses"] if hasattr(data, "files") else data, np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="Directory with scene.npz from scene.py")
    p.add_argument("--world", type=Path, required=True,
                   help="The hand-built world: .npz with blocks, origin, tex, hfov and optionally ground")
    p.add_argument("--poses", type=Path, required=True,
                   help="The video's camera poses in that world: .npz with poses (N, 5), or .npy")
    p.add_argument("--hud", type=Path, default=find_hud(),
                   help="RGBA overlay or WorldMem gameplay frame for the HUD (default: a frame in data/minecraft)")
    p.add_argument("--no-hud", action="store_true")
    p.add_argument("--ss", type=int, default=2, help="Supersampling per axis when rendering")
    p.add_argument("--anchors", type=int, default=100,
                   help="Render the replay (WorldMem's anchors) at at most this many evenly spaced input poses")
    p.add_argument("--workers", type=int)
    p.add_argument("--trust", nargs="+", choices=["ground", "sky"], default=[],
                   help="Draw these from the world as built even where the video never saw them, instead of leaving "
                        "them to WorldMem: ground (the walkable surface) and/or sky")
    args = p.parse_args()
    from video import write_video  # imports torch, so not at module level (render workers import this file)

    scene = np.load(args.run / "scene.npz")
    data = np.load(args.world)
    world = {k: data[k] for k in data.files if k in ("blocks", "origin", "tex", "ground")}
    world["hfov"] = float(data["hfov"])
    input_poses = load_poses(args.poses)
    if len(input_poses) != len(scene["frames"]):
        p.error(f"--poses has {len(input_poses)} poses for {len(scene['frames'])} video frames")
    world = trust(finish_world(world, input_poses), args.trust)
    counts = {(BLOCKS[b] if b < len(BLOCKS) else f"block_{b}"): int(c)
              for b, c in zip(*np.unique(world["blocks"][world["blocks"] > 0], return_counts=True))}
    stats = dict(world=str(args.world), poses=str(args.poses), grid=list(world["blocks"].shape), trust=args.trust,
                 blocks=counts)
    np.savez_compressed(args.run / "world.npz", **world)
    hud = None if args.no_hud else load_hud(args.hud)
    if hud is None and not args.no_hud:
        print("No HUD source found; rendering without a HUD (pass --hud)")
    picked = np.arange(0, len(input_poses), max(1, math.ceil(len(input_poses) / args.anchors)))
    poses = input_poses[picked]
    frames, known, _ = render_many(world, poses, hud, args.ss, args.workers)
    # replay.npz: the anchors for WorldMem (the world drawn at evenly spaced input poses) and every input pose,
    # which decides when a new pose counts as already seen.
    np.savez_compressed(args.run / "replay.npz", frames=frames, known=known, poses=poses, frame_numbers=picked,
                        input_poses=input_poses)
    write_video(frames, args.run / "replay.mp4")
    picks = np.linspace(0, len(poses) - 1, 6).round().astype(int)
    mask_view = np.where(known[..., None], frames, (frames * 0.3 + np.array([200, 0, 200]) * 0.7).astype(np.uint8))
    Image.fromarray(sheet([scene["frames"][picked], frames, mask_view], ["input", "block world", "unknown in magenta"],
                          picks, numbers=picked[picks])).save(args.run / "replay.jpg", quality=90)
    stats.update(hud=None if hud is None else str(args.hud), replay_known=float(known.mean()))
    (args.run / "world.json").write_text(json.dumps(stats, indent=1))
    print(f"Wrote {args.run / 'world.npz'}; the replay knows {known.mean():.1%} of its pixels", flush=True)


if __name__ == "__main__":
    main()
