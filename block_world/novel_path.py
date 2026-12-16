"""Make a new camera path through the block world, different from the input video's path.

  --level 3  excursion, the default: from the video's first pose, walk about --distance blocks (10) over the
             world's ground to open ground the video never stood on, turn --look degrees (180, so it faces
             back the way it came) and walk back. The places the video filmed, seen from several meters
             away, and some back sides and ground the video never saw. Recommended: the default (walk, turn
             and retrace) or --look 360 (a 360-degree turn at the second spot, as the video turned at its
             own). --distance 15 --look 360 goes much farther.
  --level 1  look around: the video's positions with new view directions. The view swings --yaw-amp degrees
             left and right of where the video looked; the edges of each swing were never filmed.
  --level 2  side step: the video's path moved --offset blocks sideways (positive is left), looking where the
             video looked with a gentler swing. The same places, seen from a few meters away.
  --commands "f*20,l*6,f*30"  any walk from video frame --start-frame, with Minecraft walking physics
             (f forward, l/r turn 15 degrees, s stand).

Levels 2 and 3 stand on the block world's ground at the input poses' eye height above it, like a Minecraft
player; level 1 keeps the input positions.
Writes RUN/paths/NAME.npz (poses, actions) and RUN/paths/NAME.jpg: a map of the world from above with both
paths, and six rendered views with the unknown pixels, which WorldMem will generate, in magenta.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from blockworld import find_hud, free, load_hud, load_world, render_many, sheet, stand

# video.py imports torch; it is imported inside functions so that render workers, which re-import this file
# on Windows, stay small.


def swing(count, amplitude, period):
    """A smooth left-right sweep in degrees, starting at zero."""
    return amplitude * np.sin(2 * np.pi * np.arange(count) / period)


def look_around(poses, yaw_amp=50.0, pitch_amp=8.0, period=60):
    out = poses.copy()
    out[:, 4] = (poses[:, 4] + swing(len(poses), yaw_amp, period)) % 360
    out[:, 3] = (poses[:, 3] + swing(len(poses), pitch_amp, period / 2)) % 360
    return out


def side_step(poses, offset=3.0, yaw_amp=20.0, period=80):
    """The whole path moved `offset` blocks to the left of the first view (negative: right), eased in over the
    first 1.5 seconds. A fixed shift keeps the path's shape; a shift perpendicular to the walking direction
    would swing around wildly whenever the camera stands and turns."""
    out = poses.copy()
    yaw = np.radians(poses[0, 4])
    left = np.array([np.cos(yaw), -np.sin(yaw)])  # +x is left of a camera looking along +z
    ramp = np.clip(np.arange(len(poses)) / 15, 0, 1)[:, None]
    out[:, [0, 2]] = poses[:, [0, 2]] + offset * ramp * left
    out[:, 4] = (poses[:, 4] + swing(len(poses), yaw_amp, period)) % 360
    return out


def avoid_blocks(world, poses, source):
    """Pull poses that would stand inside a block back toward the matching source pose until the body fits,
    so a shifted path slides around trees and walls instead of through them."""
    out = poses.copy()
    for t in range(len(out)):
        for share in np.linspace(1, 0, 11):
            position = source[t, :3] + share * (poses[t, :3] - source[t, :3])
            if free(world, position):
                out[t, :3] = position
                break
    return out


def blocked_walk(world, poses):
    """Minecraft-style blocking for a walk: a step into a block is not taken (the view still turns)."""
    out = poses.copy()
    for t in range(1, len(out)):
        step = poses[t, :3] - poses[t - 1, :3]
        target = out[t - 1, :3] + step
        out[t, :3] = target if free(world, target) else out[t - 1, :3]
    return out


def walkable(world):
    """Columns a player can walk in: a solid ground block with two free blocks above it, no higher than most
    columns around it (a 9x9 median). A hand-built world's ground map is the lowest block a player can stand
    on, which includes the tops of benches, planters and hedges; those are narrower than the median window,
    while curbs, steps and terraces are wider. Returns the (x, z) mask and the ground height per column."""
    blocks, ground = world["blocks"], world["ground"].astype(int)
    gx, gy, gz = blocks.shape
    x, z = np.mgrid[0:gx, 0:gz]
    g = np.clip(ground, 0, gy - 1)

    def air(y):
        return np.where(y < gy, blocks[x, np.minimum(y, gy - 1), z] == 0, True)

    terrain = cv2.medianBlur(np.clip(ground, 0, 255).astype(np.uint8), 9).astype(int)
    return (ground >= 0) & (blocks[x, g, z] > 0) & air(g + 1) & air(g + 2) & (ground <= terrain), ground


def plan_walk(world, start, distance=15.0):
    """The cheapest walk from the column under `start` (x, z) to a reachable column about `distance` blocks
    away, stepping at most one block up or down, and keeping away from walls and trees where it can.
    Returns the walk's (x, z) column centers in world coordinates."""
    import heapq
    ok, ground = walkable(world)
    origin = world["origin"]
    clearance = cv2.distanceTransform(np.pad(ok, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    cell = np.floor(np.asarray(start) - origin[[0, 2]]).astype(int)
    xs, zs = np.nonzero(ok)
    if not len(xs):
        raise ValueError("The world has no walkable ground")
    nearest = np.argmin(np.hypot(xs - cell[0], zs - cell[1]))
    begin = (int(xs[nearest]), int(zs[nearest]))
    # Dijkstra; a step within 3 blocks of an obstacle costs more, up to seven times as much right next to it.
    cost = {begin: 0.0}
    previous = {}
    queue = [(0.0, begin)]
    while queue:
        c, here = heapq.heappop(queue)
        if c > cost[here]:
            continue
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                there = (here[0] + dx, here[1] + dz)
                if (dx, dz) == (0, 0) or not (0 <= there[0] < ok.shape[0] and 0 <= there[1] < ok.shape[1]):
                    continue
                if not ok[there] or abs(int(ground[there]) - int(ground[here])) > 1:
                    continue
                if dx and dz and not (ok[here[0] + dx, here[1]] and ok[here[0], here[1] + dz]):
                    continue  # no squeezing diagonally between two blocks
                step = np.hypot(dx, dz) * (1 + 3.0 * max(0.0, 3.0 - clearance[there]))
                if c + step < cost.get(there, np.inf):
                    cost[there], previous[there] = c + step, here
                    heapq.heappush(queue, (c + step, there))
    reached = np.array(list(cost))
    away = np.hypot(reached[:, 0] - begin[0], reached[:, 1] - begin[1])
    roomy = clearance[reached[:, 0], reached[:, 1]] >= 2.5
    # Share of columns within 8 blocks that hold anything: near the edge of the world, most of the view would be
    # empty void rather than places to see from a new angle.
    content = cv2.blur(world["blocks"].any(1).astype(np.float32), (17, 17), borderType=cv2.BORDER_CONSTANT)
    # The destination: as far as `distance` allows, preferring open ground with the world all around it.
    score = (np.minimum(away, distance) + 0.5 * np.minimum(clearance[reached[:, 0], reached[:, 1]], 3) + 2 * roomy
             + 6 * content[reached[:, 0], reached[:, 1]])
    goal = tuple(reached[np.argmax(score)])
    cells = [goal]
    while cells[-1] != begin:
        cells.append(previous[cells[-1]])
    return np.array(cells[::-1], np.float64) + 0.5 + origin[[0, 2]]


def follow(points, start_pose, speed, allowed=None, turn_rate=15.0):
    """Poses that walk through `points` (x, z) at `speed` blocks per frame, looking where they walk and
    turning at most `turn_rate` degrees a frame (on the spot, before walking on, when the turn is sharp).
    Smoothing never moves a point to where `allowed(x, z)` is False."""
    # Smooth the cell-to-cell zigzag, then resample at the walking speed.
    if len(points) > 4:
        padded = np.pad(points, ((2, 2), (0, 0)), mode="edge")
        smooth = np.stack([np.convolve(padded[:, i], np.ones(5) / 5, mode="valid") for i in range(2)], 1)
        smooth[0], smooth[-1] = points[0], points[-1]
        if allowed is not None:
            keep = np.array([allowed(x, z) for x, z in smooth])
            smooth[~keep] = points[~keep]
        points = smooth
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if along[-1] < speed:
        return np.asarray(start_pose, np.float32)[None]
    samples = np.linspace(0, along[-1], max(2, int(np.ceil(along[-1] / speed)) + 1))
    xz = np.stack([np.interp(samples, along, points[:, i]) for i in range(2)], 1)
    ahead = np.diff(xz, axis=0, append=xz[-1:] + (xz[-1:] - xz[-2:-1]))
    want = np.degrees(np.arctan2(ahead[:, 0], ahead[:, 1])) % 360
    poses, yaw, t = [], float(start_pose[4]), 0
    while t < len(xz):
        turn = (want[t] - yaw + 180) % 360 - 180
        yaw = (yaw + np.clip(turn, -turn_rate, turn_rate)) % 360
        poses.append([xz[t, 0], start_pose[1], xz[t, 1], start_pose[3], yaw])
        if abs(turn) <= 3 * turn_rate:
            t += 1  # walk on while turning; stop and turn when the walk bends sharply
    return np.array(poses, np.float32)


def spin(pose, degrees=360.0, rate=15.0):
    count = max(1, int(round(abs(degrees) / rate)))
    out = np.repeat(np.asarray(pose, np.float32)[None], count, 0)
    out[:, 4] = (pose[4] + np.sign(degrees) * rate * np.arange(1, count + 1)) % 360
    return out


def excursion(world, poses, distance=10.0, look=180.0, speed=0.216):
    """Level 3: from the video's first pose, walk about `distance` blocks to open ground the video never stood
    on, turn `look` degrees on the spot, and walk back. 0.216 blocks a frame is Minecraft's walking speed."""
    pitch = ((np.median((poses[:, 3] + 180) % 360) - 180) + 360) % 360
    start = poses[0].copy()
    start[3] = pitch
    points = plan_walk(world, start[[0, 2]], distance)
    points = np.vstack([start[[0, 2]], points])
    ok, _ = walkable(world)
    origin = world["origin"]

    def allowed(x, z):
        i, k = int(np.floor(x - origin[0])), int(np.floor(z - origin[2]))
        return 0 <= i < ok.shape[0] and 0 <= k < ok.shape[1] and bool(ok[i, k])

    out = follow(points, start, speed, allowed)
    around = spin(out[-1], look)
    back = follow(points[::-1], around[-1], speed, allowed)
    return np.concatenate([start[None], out, around, back])


def top_view(world, scale=4):
    """Map of the world from above: each column's highest block in its top-face color; +x drawn to the left
    and +z up, so yaw 0 points up."""
    blocks, tex = world["blocks"], world["tex"]
    solid = blocks > 0
    top = blocks.shape[1] - 1 - np.argmax(solid[:, ::-1, :], axis=1)
    kind = np.take_along_axis(blocks, top[:, None, :], 1)[:, 0, :]
    colors = tex[:, 0].reshape(len(tex), -1, 3).mean(1)
    image = np.where(solid.any(1)[..., None], colors[kind], 255).astype(np.uint8)  # (x, z, 3)
    image = image[::-1, ::-1].transpose(1, 0, 2)  # rows: z descending, columns: x descending
    return cv2.resize(np.ascontiguousarray(image), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def draw_paths(world, paths, scale=4):
    image = top_view(world, scale)
    gx, _, gz = world["blocks"].shape
    origin = world["origin"]

    def pixel(x, z):
        return int((gx - (x - origin[0])) * scale), int((gz - (z - origin[2])) * scale)

    for poses, color in paths:
        points = [pixel(p[0], p[2]) for p in poses]
        cv2.polylines(image, [np.array(points, np.int32)], False, color, 2, cv2.LINE_AA)
        for t in range(0, len(poses), 10):
            yaw = np.radians(poses[t, 4])
            end = pixel(poses[t, 0] + 2.5 * np.sin(yaw), poses[t, 2] + 2.5 * np.cos(yaw))
            cv2.line(image, points[t], end, color, 1, cv2.LINE_AA)
        cv2.circle(image, points[0], 4, color, -1)
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="Directory with scene.npz and world.npz")
    p.add_argument("--level", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--name", help="Output name (default: level1, level2, level3 or commands)")
    p.add_argument("--yaw-amp", type=float, help="Swing of the view in degrees (level 1: 50, level 2: 20)")
    p.add_argument("--offset", type=float, default=3.0, help="Level 2 sideways offset in blocks, positive is left")
    p.add_argument("--distance", type=float, default=10.0, help="Level 3: how far to walk, in blocks")
    p.add_argument("--look", type=float, default=180.0,
                   help="Level 3: degrees to turn at the far end before walking back (positive is left)")
    p.add_argument("--commands", help="Walk these commands from --start-frame instead of a level")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--hud", type=Path, default=find_hud())
    p.add_argument("--no-preview", action="store_true", help="Skip rendering the six preview views")
    args = p.parse_args()
    from video import parse_commands, path_actions, scripted_path

    world = load_world(args.run / "world.npz")
    source = np.load(args.run / "replay.npz")["input_poses"]
    if args.commands:
        poses, _ = scripted_path(source[args.start_frame], parse_commands(args.commands), velocity=0.0)
        name, level = args.name or "commands", None
    elif args.level == 1:
        poses = look_around(source, 50.0 if args.yaw_amp is None else args.yaw_amp)
        name, level = args.name or "level1", 1
    elif args.level == 2:
        poses = avoid_blocks(world, side_step(source, args.offset, 20.0 if args.yaw_amp is None else args.yaw_amp), source)
        name, level = args.name or "level2", 2
    else:
        poses = excursion(world, source, args.distance, args.look)
        name, level = args.name or "level3", 3
    if args.commands:
        poses = blocked_walk(world, poses)
    if level != 1:
        # Stand on the ground, at the same eye height above it as the input poses (a hand-built world may use
        # its own); level 1 keeps the input positions exactly.
        lift = float(np.median(source[:, 1] - stand(world, source, smooth=1)[:, 1]))
        poses = stand(world, poses)
        poses[:, 1] += lift
    speed = float(np.median(np.linalg.norm(np.diff(source[:, [0, 2]], axis=0), axis=1))) or 0.1
    actions = path_actions(poses, max(speed, 0.05))
    poses[:, 3:] %= 360
    out = args.run / "paths"
    out.mkdir(exist_ok=True)
    np.savez(out / f"{name}.npz", poses=poses, actions=actions, level=-1 if level is None else level)

    overview = draw_paths(world, [(source, (40, 90, 200)), (poses, (220, 40, 40))])
    meta = dict(name=name, level=level, frames=len(poses), commands=args.commands,
                path_length_blocks=float(np.linalg.norm(np.diff(poses[:, [0, 2]], axis=0), axis=1).sum()),
                farthest_from_video_blocks=float(max(np.min(np.linalg.norm(source[:, [0, 2]] - q[[0, 2]], axis=1))
                                                     for q in poses)))
    if not args.no_preview:
        picks = np.linspace(0, len(poses) - 1, 6).round().astype(int)
        frames, known, _ = render_many(world, poses[picks], load_hud(args.hud), ss=1)
        marked = np.where(known[..., None], frames, (frames * 0.3 + np.array([200, 0, 200]) * 0.7).astype(np.uint8))
        views = sheet([marked], [name], range(len(picks)), numbers=picks)
        meta["preview_frames"] = picks.tolist()
        meta["preview_known"] = [round(float(k.mean()), 3) for k in known]
        scale = 480 / overview.shape[0]
        overview = cv2.resize(overview, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        canvas = np.full((overview.shape[0] + views.shape[0], max(overview.shape[1], views.shape[1]), 3), 255, np.uint8)
        canvas[:overview.shape[0], :overview.shape[1]] = overview
        canvas[overview.shape[0]:, :views.shape[1]] = views
        overview = canvas
    cv2.putText(overview, "blue: video path, red: new path", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                cv2.LINE_AA)
    cv2.imwrite(str(out / f"{name}.jpg"), cv2.cvtColor(overview, cv2.COLOR_RGB2BGR))
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"Wrote {out / name}.npz: {len(poses)} frames, {meta['path_length_blocks']:.1f} blocks, at most "
          f"{meta['farthest_from_video_blocks']:.1f} blocks from the video's path", flush=True)


if __name__ == "__main__":
    main()
