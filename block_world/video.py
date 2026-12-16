"""Video input and output, camera-path estimation, and temporally stable frame conversion.

Poses follow WorldMem's normalized convention (its dataset loader's `normalize_pose`): (x, y, z, pitch, yaw)
in blocks and degrees, with the first camera at the origin and +y up. At yaw 0 the camera looks along +z and
its +x axis points left. Turning right lowers yaw, and positive pitch looks down. Frame t is observed at
poses[t], after actions[t] moved the camera from poses[t - 1].
"""
import math

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

from camera import intrinsics, world_from_camera
from model import SEED_SIZE, WORK_SIZE, as_image, to_frame

FPS = 10
TURN_DEGREES = 15  # One WorldMem camera action turns the view this far.
FORWARD, LOOK, TURN = 11, 15, 16  # Indices in WorldMem's 25-value action vector.


def read_video(path, start=0.0, duration=None, fps=FPS, size=SEED_SIZE):
    """Decode a clip as RGB uint8 frames, resampled to `fps` and center-cropped to 16:9 at `size`."""
    width, height = size
    crop = f"crop=w=min(iw\\,ih*{width}/{height}):h=min(ih\\,iw*{height}/{width})"
    output = ["-vf", f"fps={fps},{crop},scale={width}:{height}:flags=area"]
    if duration is not None:
        output = ["-t", str(duration)] + output
    reader = imageio_ffmpeg.read_frames(str(path), input_params=["-ss", str(start)],
                                        output_params=output, pix_fmt="rgb24")
    next(reader)  # metadata
    frames = [np.frombuffer(raw, np.uint8).reshape(height, width, 3) for raw in reader]
    if not frames:
        raise ValueError(f"No frames decoded from {path} at {start}s")
    return np.stack(frames)


def write_video(frames, path, fps=FPS):
    height, width = frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, codec="libx264",
                                         output_params=["-crf", "17", "-movflags", "+faststart"],
                                         pix_fmt_out="yuv420p", macro_block_size=8, ffmpeg_log_level="error")
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame))
    writer.close()


def _track(gray0, gray1):
    """Corners tracked from gray0 to gray1 that survive a forward-backward check."""
    corners = cv2.goodFeaturesToTrack(gray0, maxCorners=1200, qualityLevel=0.005, minDistance=6)
    if corners is None:
        return np.empty((0, 2)), np.empty((0, 2))
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    ahead, ok1, _ = cv2.calcOpticalFlowPyrLK(gray0, gray1, corners, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray1, gray0, ahead, None, **lk)
    good = (ok1[:, 0] == 1) & (ok2[:, 0] == 1) & (np.linalg.norm(corners - back, axis=-1)[:, 0] < 0.7)
    return corners[good, 0].astype(np.float64), ahead[good, 0].astype(np.float64)


def _kabsch(bearing0, bearing1):
    u, _, vt = np.linalg.svd(bearing1.T @ bearing0)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def _rotation_only(bearing0, bearing1, tolerance, rng, trials=300):
    """Rotation R with bearing1 ~ R bearing0 by RANSAC over pairs of matches, refit on the inliers.

    Repetitive textures, such as rows of Minecraft blocks, produce consistent but wrong matches, so a plain
    least-squares fit is not enough."""
    best = np.zeros(len(bearing0), bool)
    for _ in range(trials):
        pick = rng.choice(len(bearing0), 2, replace=False)
        rotation = _kabsch(bearing0[pick], bearing1[pick])
        inliers = np.linalg.norm(bearing1 - bearing0 @ rotation.T, axis=1) < tolerance
        if inliers.sum() > best.sum():
            best = inliers
    for _ in range(2):
        rotation = _kabsch(bearing0[best], bearing1[best])
        best = np.linalg.norm(bearing1 - bearing0 @ rotation.T, axis=1) < tolerance
    return rotation, best


def _pixel_residual(points0, points1, rotation, K):
    """Median pixel distance between points1 and points0 moved by `rotation` alone (translation parallax)."""
    rays = np.c_[points0, np.ones(len(points0))] @ np.linalg.inv(K).T @ rotation.T @ K.T
    return float(np.median(np.linalg.norm(rays[:, :2] / rays[:, 2:] - points1, axis=1)))


def estimate_hfov(frames, candidates=range(40, 125, 5)):
    """Pick the horizontal field of view under which the most tracked corners move like a pure rotation.

    Turning the camera moves distant points the same way for the true focal length only, so a wrong
    guess leaves more matches unexplained."""
    grays = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames]
    pairs = [p for p in (_track(a, b) for a, b in zip(grays, grays[1:])) if len(p[0]) >= 15]
    if not pairs:
        raise ValueError("Too few trackable corners to estimate the field of view; pass --hfov")
    scores = {}
    for hfov in candidates:
        K_inv = np.linalg.inv(intrinsics(*frames[0].shape[1::-1], hfov))
        rng = np.random.default_rng(0)
        fractions = []
        for points0, points1 in pairs:
            bearing0 = np.c_[points0, np.ones(len(points0))] @ K_inv.T
            bearing1 = np.c_[points1, np.ones(len(points1))] @ K_inv.T
            _, still = _rotation_only(bearing0 / np.linalg.norm(bearing0, axis=1, keepdims=True),
                                      bearing1 / np.linalg.norm(bearing1, axis=1, keepdims=True),
                                      2.0 * K_inv[0, 0], rng, trials=100)
            fractions.append(still.mean())
        scores[hfov] = float(np.mean(fractions))
    return max(scores, key=scores.get), scores


def estimate_poses(frames, hfov=100.0, speed=0.14, pitch=0.0, min_parallax=0.6, far_rows=0.55):
    """Estimate a WorldMem camera path from RGB frames by monocular visual odometry.

    Rotation comes from tracked corners. A single camera cannot measure distance, so the walking speed is
    `speed` blocks per frame (0.14 is 1.4 m/s at 10 fps), scaled down when the translation parallax is
    small; below `min_parallax` pixels the camera is treated as standing still. Returns poses (T, 5),
    actions (T, 25) and per-step diagnostics.
    """
    height, width = frames[0].shape[:2]
    K = intrinsics(width, height, hfov)
    K_inv = np.linalg.inv(K)
    grays = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames]
    # World frame in OpenCV axes (x right, y down, z forward), leveled; the first camera may look down.
    p = math.radians(pitch)
    world_from_camera = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    rng = np.random.default_rng(0)
    orientations, steps, info = [world_from_camera], [np.zeros(2)], []
    for gray0, gray1 in zip(grays, grays[1:]):
        points0, points1 = _track(gray0, gray1)
        rotation, direction, parallax, matches = np.eye(3), np.zeros(2), 0.0, len(points0)
        if matches >= 15:
            bearing0 = np.c_[points0, np.ones(matches)] @ K_inv.T
            bearing1 = np.c_[points1, np.ones(matches)] @ K_inv.T
            bearing0 /= np.linalg.norm(bearing0, axis=1, keepdims=True)
            bearing1 /= np.linalg.norm(bearing1, axis=1, keepdims=True)
            # Walking makes nearby ground slide down the frame, which a rotation fit reads as tilting up.
            # Fit the rotation to the upper part of the frame, usually distant trees and buildings.
            far = points0[:, 1] < far_rows * height
            fit = far if far.sum() >= max(15, matches // 4) else np.ones(matches, bool)
            rotation, _ = _rotation_only(bearing0[fit], bearing1[fit], 2.0 / K[0, 0], rng)
            still = np.linalg.norm(bearing1 - bearing0 @ rotation.T, axis=1) < 2.0 / K[0, 0]
            # Many matches that a pure rotation cannot explain suggest the camera also moved.
            if still.mean() < 0.85:
                E, inliers = cv2.findEssentialMat(points0, points1, K, cv2.RANSAC, 0.999, 0.75)
                if E is not None and E.shape == (3, 3):
                    _, R, t, inliers = cv2.recoverPose(E, points0, points1, K, mask=inliers)
                    inliers = inliers[:, 0] > 0
                    if inliers.sum() >= max(15, matches // 2):
                        parallax = _pixel_residual(points0[inliers], points1[inliers], R, K)
                    if parallax >= min_parallax:
                        rotation = R
                        # Camera displacement in the previous camera's axes, then in world axes.
                        move = world_from_camera @ (-R.T @ t[:, 0])
                        direction = np.array([move[0], move[2]]) / max(np.hypot(move[0], move[2]), 1e-9)
                    else:
                        parallax = 0.0
        world_from_camera = world_from_camera @ rotation.T
        orientations.append(world_from_camera)
        steps.append(direction)
        info.append(dict(matches=matches, parallax=parallax))
    parallax = np.array([0.0] + [s["parallax"] for s in info])
    moving = parallax[parallax >= min_parallax]
    reference = np.percentile(moving, 60) if len(moving) else 1.0
    pace = speed * np.clip(parallax / reference, 0, 1)
    pace = np.convolve(np.pad(pace, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    # Smooth the walking direction over five frames; single essential-matrix estimates are noisy.
    steps = np.array(steps)
    smoothed = np.stack([np.convolve(np.pad(steps[:, i], 2, mode="edge"), np.ones(5) / 5, mode="valid")
                         for i in range(2)], 1)
    smoothed /= np.maximum(np.linalg.norm(smoothed, axis=1, keepdims=True), 1e-9)
    smoothed[parallax < min_parallax] = 0
    forward = np.array([R[:, 2] for R in orientations])
    yaw = -np.degrees(np.unwrap(np.arctan2(forward[:, 0], forward[:, 2])))
    look = np.degrees(np.arctan2(forward[:, 1], np.hypot(forward[:, 0], forward[:, 2])))
    poses = np.zeros((len(frames), 5), np.float32)
    # OpenCV right is WorldMem -x, OpenCV forward is WorldMem +z.
    poses[:, 0] = -np.cumsum(smoothed[:, 0] * pace)
    poses[:, 2] = np.cumsum(smoothed[:, 1] * pace)
    poses[:, 3] = look
    poses[:, 4] = yaw
    actions = path_actions(poses, speed)
    poses[:, 3:] %= 360
    return poses, actions, info


def rotate_view(image, source_pose, target_pose, hfov):
    """Turn a frame seen from source_pose toward target_pose's view direction, ignoring the change in
    position. Returns the warped frame and a mask of the pixels the source frame actually saw."""
    height, width = image.shape[:2]
    K = intrinsics(width, height, hfov)
    # Maps target pixels to source pixels: back-project, rotate into the source camera, project.
    H = K @ world_from_camera(source_pose).T @ world_from_camera(target_pose) @ np.linalg.inv(K)
    warped = cv2.warpPerspective(image, H, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
    ys, xs = np.mgrid[0:height, 0:width]
    rays = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = rays[:, 0] / rays[:, 2], rays[:, 1] / rays[:, 2]
    seen = (rays[:, 2] > 0) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    return warped, seen.reshape(height, width)


def path_actions(poses, speed):
    """WorldMem action vectors that describe each step of a continuous camera path."""
    actions = np.zeros((len(poses), 25), np.float32)
    step = np.linalg.norm(np.diff(poses[:, [0, 2]], axis=0), axis=1)
    turn = (np.diff(poses[:, 4]) + 180) % 360 - 180
    look = (np.diff(poses[:, 3]) + 180) % 360 - 180
    actions[1:, FORWARD] = step > 0.3 * speed
    # Camera actions are 15-degree steps in training; smaller turns get proportionally smaller values.
    actions[1:, TURN] = np.clip(-turn / TURN_DEGREES, -1, 1)
    actions[1:, LOOK] = np.clip(look / TURN_DEGREES, -1, 1)
    return actions


def scripted_path(start_pose, commands, velocity=0.0):
    """Extend a path with WorldMem's walking physics. Commands: f (forward), l/r (turn), s (stand)."""
    pose = np.array(start_pose, np.float64)
    poses, actions = [], []
    for command in commands:
        action = np.zeros(25, np.float32)
        if command in "lr":
            action[TURN] = 1 if command == "r" else -1
            pose[4] = (pose[4] - TURN_DEGREES * action[TURN]) % 360
        wish = 1.0 if command == "f" else 0.0
        action[FORWARD] = wish
        # Minecraft walking: v <- 0.546 v + 0.098 per step, about 0.216 blocks per step at full speed.
        velocity = velocity * 0.546 + 0.098 * wish
        yaw = math.radians(pose[4])
        pose[0] += velocity * math.sin(yaw)
        pose[2] += velocity * math.cos(yaw)
        poses.append(pose.copy())
        actions.append(action)
    return np.array(poses, np.float32), np.array(actions, np.float32)


def parse_commands(text):
    """Expand 'f*10,l*6,f*5' into a string of single-letter commands."""
    commands = ""
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, count = part.partition("*")
        if name not in ("f", "l", "r", "s"):
            raise ValueError(f"Unknown command {name!r}; use f, l, r or s")
        commands += name * int(count or 1)
    return commands


def small_gray(frame):
    return cv2.cvtColor(cv2.resize(frame, WORK_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


class FlowLink:
    """Dense optical flow between consecutive grayscale frames, with an occlusion check."""

    def __init__(self):
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, gray, previous_gray):
        """Return where each current pixel was in the previous frame, and whether that link is reliable:
        the flow there and back must agree, and the source must lie inside the frame."""
        height, width = gray.shape
        grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).astype(np.float32)
        backward = self.flow.calc(gray, previous_gray, None)
        forward = self.flow.calc(previous_gray, gray, None)
        source = grid + backward
        returned = cv2.remap(forward, source, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mismatch = np.linalg.norm(returned + backward, axis=-1)
        limit = 0.5 + 0.01 * (np.square(backward).sum(-1) + np.square(returned).sum(-1))
        inside = (source[..., 0] >= 0) & (source[..., 0] <= width - 1) & (source[..., 1] >= 0) & (source[..., 1] <= height - 1)
        return source, (mismatch < limit) & inside


def carry_forward(previous, current, source, reliable, weight):
    """Blend `current` with `previous` moved along the flow `source`, where the flow is reliable."""
    alpha = cv2.GaussianBlur(reliable.astype(np.float32), (5, 5), 0)[..., None] * weight
    return alpha * warp(previous.astype(np.float32), source) + (1 - alpha) * current.astype(np.float32)


def warp(image, source):
    return cv2.remap(image, source, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def convert_frames(gen, frames, device, smooth=0.5):
    """Convert frames with the generator, then blend each result with the previous one where optical flow
    from the input video reliably links them. `smooth` is the largest weight given to the previous frame."""
    link = FlowLink()
    outputs, previous, previous_gray = [], None, None
    for frame in frames:
        with torch.inference_mode():
            out = gen(to_frame(Image.fromarray(frame)).unsqueeze(0).to(device))[0]
        out = np.asarray(as_image(out)).astype(np.float32)
        gray = small_gray(frame)
        if smooth > 0 and previous is not None:
            out = carry_forward(previous, out, *link(gray, previous_gray), smooth)
        outputs.append(out)
        previous, previous_gray = out, gray
    return np.stack([cv2.resize(np.rint(o).astype(np.uint8), SEED_SIZE, interpolation=cv2.INTER_NEAREST)
                     for o in outputs])
