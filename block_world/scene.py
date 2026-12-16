"""Turn a video clip into a scene: frames, metric depth, intrinsics and camera poses in WorldMem's axes.

1. Decode the clip at 10 fps and center-crop it to 640x360 (video.read_video).
2. Estimate metric depth for every frame with Depth Anything V2 (outdoor, metric).
3. Estimate the horizontal field of view from how corners move between frames (video.estimate_hfov),
   unless --hfov is given.
4. Measure the camera's motion frame to frame: corners tracked into the next frame are lifted to 3D with
   the previous frame's depth and solved with PnP + RANSAC. This measures how far the camera walked, where
   convert_video.py has to assume a walking speed.
5. Fit the ground plane in the first frames. It defines "up", so pitch is measured against the ground,
   and its distance below the camera rescales everything so the eye is 1.62 blocks (Minecraft's eye
   height) above the ground.
6. With --terrain flat (the default), replace each camera's height by its own measured height above the
   ground in front of it. Odometry slowly drifts up or down, which would put the same lawn at different
   heights in different frames; this keeps the ground flat at the cost of real slopes and stairs.

The output scene.npz holds:
  frames (N, 360, 640, 3) uint8   the video frames
  depth  (N, 360, 640) float16    z-depth in blocks
  K      (3, 3)                   pinhole intrinsics at 640x360
  R      (N, 3, 3)                camera-to-world rotation; columns are the camera's right, down and forward
                                  axes in WorldMem's world axes (x left at yaw 0, y up, z forward at yaw 0)
  C      (N, 3)                   camera (eye) positions in blocks; the first camera is at the origin
  poses  (N, 5)                   WorldMem poses (x, y, z, pitch, yaw) in blocks and degrees, positive pitch
                                  looks down
  plus fps, hfov, eye_height_m (the measured height before rescaling) and scale (blocks per depth unit).
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from video import FPS, _rotation_only, _track, estimate_hfov, intrinsics, read_video

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
DEPTH_REVISION = "fd2c22027eaf20374204f14099b8341e1925ad39"
EYE_HEIGHT = 1.62  # Minecraft's eye height in blocks


@torch.inference_mode()
def estimate_depth(frames, device, batch=8):
    """Metric z-depth in meters for each frame, at the frame's resolution, in float16 (a 5-minute video at
    3 fps would need 0.8 GB in float32; float16 keeps about 3 significant digits, as scene.npz does)."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL, revision=DEPTH_REVISION)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, revision=DEPTH_REVISION).to(device).eval()
    depth = np.empty(frames.shape[:3], np.float16)
    for i in range(0, len(frames), batch):
        inputs = processor(images=list(frames[i:i + batch]), return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            predicted = model(**inputs).predicted_depth
        predicted = F.interpolate(predicted.float()[:, None], frames.shape[1:3], mode="bilinear", align_corners=False)
        depth[i:i + batch] = predicted[:, 0].cpu().numpy()
    if not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError("Depth model returned invalid depth")
    return depth


def backproject(points, depth, K):
    """Pixel coordinates (M, 2) and z-depths (M,) to camera coordinates (x right, y down, z forward)."""
    x = (points[:, 0] - K[0, 2]) / K[0, 0] * depth
    y = (points[:, 1] - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], 1)


def sample(image, points):
    """Bilinear samples of a single-channel image at float pixel coordinates (M, 2)."""
    xy = points.astype(np.float32).reshape(-1, 1, 2)
    return cv2.remap(image.astype(np.float32), xy[..., 0], xy[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)[:, 0]


def estimate_motion(frames, depth, K, max_depth=30.0, max_step=1.0):
    """Camera-to-first-camera transforms (N, 4, 4), in the depth's units, and per-step diagnostics."""
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    rng = np.random.default_rng(0)
    transforms, log = [np.eye(4)], []
    last_translation = np.zeros(3)
    for t in range(1, len(frames)):
        p0, p1 = _track(grays[t - 1], grays[t])
        step = np.eye(4)  # maps camera t-1 coordinates to camera t coordinates
        method, inliers = "none", 0
        if len(p0) >= 12:
            d0 = sample(depth[t - 1], p0)
            ok = (d0 > 0.3) & (d0 < max_depth)
            if ok.sum() >= 12:
                found, rvec, tvec, idx = cv2.solvePnPRansac(
                    backproject(p0[ok], d0[ok], K), p1[ok].astype(np.float64), K, None,
                    iterationsCount=300, reprojectionError=2.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
                if found and idx is not None and len(idx) >= 10:
                    idx = idx[:, 0]
                    found, rvec, tvec = cv2.solvePnP(backproject(p0[ok][idx], d0[ok][idx], K),
                                                     p1[ok][idx].astype(np.float64), K, None, rvec, tvec,
                                                     useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                    rotation, _ = cv2.Rodrigues(rvec)
                    translation = tvec[:, 0]
                    # A step longer than a fast walk is a depth or tracking failure: keep the rotation and
                    # repeat the previous step's translation.
                    if np.linalg.norm(translation) > max_step:
                        translation = last_translation
                    step[:3, :3], step[:3, 3] = rotation, translation
                    method, inliers = "pnp", int(len(idx))
            if method == "none":
                bearing0 = np.linalg.solve(K, np.c_[p0, np.ones(len(p0))].T).T
                bearing1 = np.linalg.solve(K, np.c_[p1, np.ones(len(p1))].T).T
                bearing0 /= np.linalg.norm(bearing0, axis=1, keepdims=True)
                bearing1 /= np.linalg.norm(bearing1, axis=1, keepdims=True)
                rotation, keep = _rotation_only(bearing0, bearing1, math.radians(0.3), rng)
                step[:3, :3] = rotation  # bearings of frame t ~ rotation @ bearings of frame t-1
                step[:3, 3] = last_translation
                method, inliers = "rotation", int(keep.sum())
        last_translation = step[:3, 3]
        transforms.append(transforms[-1] @ np.linalg.inv(step))
        log.append(dict(frame=t, method=method, inliers=inliers, tracked=int(len(p0)),
                        step=float(np.linalg.norm(step[:3, 3]))))
    return np.stack(transforms), log


def fit_ground(frames_depth, transforms, K, frames=5, rows=0.55, max_depth=12.0, seed=0, which=None):
    """Ground plane in first-camera coordinates from the lower image rows of the first frames.

    Returns the unit normal pointing up (toward the camera) and the first camera's height above it, or
    (None, None) when no roughly horizontal plane is found."""
    height, width = frames_depth.shape[1:]
    vs, us = np.mgrid[int(rows * height):height:4, 0:width:4]
    pixels = np.stack([us.ravel(), vs.ravel()], 1).astype(np.float64)
    points = []
    for t in (range(min(frames, len(frames_depth))) if which is None else which):
        d = frames_depth[t][vs.ravel(), us.ravel()].astype(np.float32)
        ok = (d > 0.3) & (d < max_depth)
        local = backproject(pixels[ok], d[ok], K)
        points.append(local @ transforms[t][:3, :3].T + transforms[t][:3, 3])
    points = np.concatenate(points)
    if len(points) < 200:
        return None, None
    rng = np.random.default_rng(seed)
    best, best_count = None, 0
    for _ in range(400):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if normal[1] > 0:  # camera y points down; the ground normal should point up (negative y)
            normal = -normal
        if normal[1] > -math.cos(math.radians(40)):  # more than 40 degrees from the camera's vertical
            continue
        distance = -normal @ a
        count = int((np.abs(points @ normal + distance) < 0.05 * np.maximum(1.0, np.linalg.norm(points, axis=1))).sum())
        if count > best_count:
            best, best_count = (normal, distance), count
    if best is None or best_count < 0.2 * len(points):
        return None, None
    normal, distance = best
    inlier = np.abs(points @ normal + distance) < 0.05 * np.maximum(1.0, np.linalg.norm(points, axis=1))
    # Refine with a least-squares plane through the inliers.
    centered = points[inlier] - points[inlier].mean(0)
    normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    if normal[1] > 0:
        normal = -normal
    distance = -normal @ points[inlier].mean(0)
    if distance < 0.3:
        return None, None
    return normal, float(distance)  # distance is the first camera's height above the plane


def to_worldmem(transforms, up):
    """Rotate first-camera coordinates into WorldMem axes: y up, z the first view's ground direction."""
    forward = np.array([0.0, 0.0, 1.0]) - up[2] * up
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    axes = np.stack([left, up, forward])  # rows: WorldMem x, y, z in first-camera coordinates
    R = np.einsum("ij,njk->nik", axes, transforms[:, :3, :3])
    C = transforms[:, :3, 3] @ axes.T
    return R, C


def poses_from(R, C):
    """WorldMem (x, y, z, pitch, yaw) from camera-to-world rotations and positions."""
    forward = R[:, :, 2]
    yaw = np.degrees(np.arctan2(forward[:, 0], forward[:, 2])) % 360
    pitch = np.degrees(np.arctan2(-forward[:, 1], np.hypot(forward[:, 0], forward[:, 2]))) % 360
    return np.column_stack([C, pitch, yaw]).astype(np.float32)


def heights_above_ground(depth, K, R, step=4, near=1.5, far=8.0, scale=1.0):
    """Per frame, the camera's height above the ground: the median drop to points on upward-facing surfaces
    `near` to `far` units away horizontally, interpolated over frames that see too little ground. Depth is
    multiplied by `scale` first (frame by frame, so a long video's depth is not copied)."""
    from blockworld import surface_normals, unit_rays
    rays, vs, us = unit_rays(K, depth.shape[1], depth.shape[2], step)
    heights = np.full(len(depth), np.nan)
    for t in range(len(depth)):
        local = rays * (depth[t][vs, us].astype(np.float32) * scale)[..., None]
        up = (surface_normals(local) @ R[t].T)[..., 1]
        offset = local @ R[t].T
        reach = np.hypot(offset[..., 0], offset[..., 2])
        ground = (up > 0.85) & (reach > near) & (reach < far) & (offset[..., 1] < 0)
        if ground.sum() >= 30:
            heights[t] = -np.median(offset[..., 1][ground])
    known = np.isfinite(heights)
    if not known.any():
        return None
    heights = np.interp(np.arange(len(heights)), np.flatnonzero(known), heights[known])
    pad = np.pad(heights, 4, mode="edge")
    return np.array([np.median(pad[t:t + 9]) for t in range(len(heights))])


def build_scene(frames, depth_m, hfov, terrain="flat"):
    K = intrinsics(frames.shape[2], frames.shape[1], hfov)
    transforms, log = estimate_motion(frames, depth_m, K)
    up, height = fit_ground(depth_m, transforms, K)
    if up is None:
        print("No ground plane found; assuming a level first camera 1.6 m above the ground", flush=True)
        up, height = np.array([0.0, -1.0, 0.0]), 1.6
    scale = EYE_HEIGHT / height
    R, C = to_worldmem(transforms, up)
    C = C * scale
    info = dict(eye_height_m=height, scale=scale, steps=log, height_correction=0.0)
    if terrain == "flat":
        above = heights_above_ground(depth_m, K, R, scale=scale)
        if above is not None:
            flat = above - above[0]  # the first camera stays at the origin
            info["height_correction"] = float(np.abs(C[:, 1] - flat).max())
            C[:, 1] = flat
    depth = np.empty(depth_m.shape, np.float16)
    for i in range(0, len(depth), 64):
        depth[i:i + 64] = depth_m[i:i + 64] * scale
    return dict(frames=frames, depth=depth, K=K, R=R.astype(np.float32),
                C=C.astype(np.float32), poses=poses_from(R, C), fps=FPS, hfov=float(hfov),
                eye_height_m=height, scale=scale), info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("run", type=Path, help="Output directory")
    p.add_argument("--start", type=float, default=0.0, help="Clip start in seconds")
    p.add_argument("--duration", type=float, default=10.0, help="Clip length in seconds")
    p.add_argument("--fps", type=float, default=FPS, help="Frames per second to sample (lower it for long videos)")
    p.add_argument("--hfov", default="auto", help="Horizontal field of view in degrees, or auto")
    p.add_argument("--terrain", choices=["flat", "odometry"], default="flat",
                   help="flat: camera heights from the ground below each frame; odometry: as measured")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    frames = read_video(args.video, args.start, args.duration, fps=args.fps)
    print(f"Decoded {len(frames)} frames", flush=True)
    hfov = estimate_hfov(frames)[0] if args.hfov == "auto" else float(args.hfov)
    depth = estimate_depth(frames, torch.device(args.device))
    print(f"Depth done, field of view {hfov:.0f} degrees", flush=True)
    scene, info = build_scene(frames, depth, hfov, args.terrain)
    scene["fps"] = args.fps
    np.savez_compressed(args.run / "scene.npz", **scene)
    steps = info.pop("steps")
    poses = scene["poses"]
    path = np.linalg.norm(np.diff(scene["C"][:, [0, 2]], axis=0), axis=1).sum()
    summary = dict(source=str(args.video), start=args.start, frames=len(frames), fps=args.fps, hfov=hfov,
                   terrain=args.terrain, height_correction_blocks=info["height_correction"],
                   eye_height_m=info["eye_height_m"], blocks_per_meter=info["scale"],
                   path_length_blocks=float(path), yaw_range=[float(poses[:, 4].min()), float(poses[:, 4].max())],
                   pnp_steps=sum(s["method"] == "pnp" for s in steps),
                   rotation_only_steps=sum(s["method"] == "rotation" for s in steps),
                   untracked_steps=sum(s["method"] == "none" for s in steps), steps=steps)
    (args.run / "scene.json").write_text(json.dumps(summary, indent=1))
    print(f"Wrote {args.run / 'scene.npz'}: eye {info['eye_height_m']:.2f} m above ground, "
          f"path {path:.1f} blocks", flush=True)


if __name__ == "__main__":
    main()
