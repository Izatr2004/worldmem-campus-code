"""Encode observed video views and retrieve them during a one-camera WorldMem walk."""
from pathlib import Path
import json

import numpy as np
import torch
from PIL import Image

MEMORY_NAMES = ("latent_frames", "actions", "poses", "camera_to_world", "frame_ticks")


def encode_video_bank(model, manifest_path, device):
    """Encode each observation through upstream initialization, preserving capture times."""
    rows = json.loads(Path(manifest_path).read_text())["views"]
    count = len(rows)
    if count < model.n_tokens + model.memory_condition_length:
        raise ValueError("Provide enough observations for distinct local context and memory slots")
    ticks = np.asarray([r["tick_10hz"] for r in rows])
    if ticks.ndim != 1 or ticks.dtype.kind not in "iuf":
        raise ValueError("Frame times must be numeric 10 Hz ticks")
    # The model's sinusoidal timestamp embedding accepts fractional ticks. A new
    # generated frame still advances one tick (0.1 s) after the last observation.
    ticks = ticks.astype(np.float32 if ticks.dtype.kind == "f" else np.int64)
    if not np.isfinite(ticks).all() or np.any(np.diff(ticks) <= 0):
        raise ValueError("The bank must have finite, strictly increasing frame timestamps")
    states = []
    for row in rows:
        pose = np.asarray(row["pose"], np.float32)
        if pose.shape != (5,) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite five-component camera pose")
        with Image.open(Path(manifest_path).parent / row["input"]) as image:
            if image.mode != "RGB" or image.size != (640, 360):
                raise ValueError("Expected 640x360 RGB frames")
            frame = np.ascontiguousarray(np.asarray(image, np.float32).transpose(2, 0, 1) / 255)
        frame, latent, action, observed_pose, c2w, _ = model.interactive(
            frame, np.zeros(25, np.float32), pose, device, None, None, None, None, None)
        states.append((latent, action, observed_pose, c2w))
    bank = [np.concatenate(part) for part in zip(*states)] + [ticks[:, None]]
    if not all(np.isfinite(x).all() for x in bank):
        raise ValueError("The encoded bank contains nonfinite entries")
    return frame, bank


def nearest_recorded_view(recorded_poses, target):
    """Rank recorded cameras by position and viewing direction, with a close-match preference."""
    position_cost = ((recorded_poses[:, :3] - target[:3]) / 2.0).square().sum(dim=1)
    pitch, yaw = torch.deg2rad(recorded_poses[:, 3:5]).unbind(dim=1)
    target_pitch, target_yaw = torch.deg2rad(target[3:5]).unbind()
    cosine = pitch.sin() * target_pitch.sin() + pitch.cos() * target_pitch.cos() * (yaw - target_yaw).cos()
    angle = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
    cost = position_cost + (angle / 15.0).square()
    close = (position_cost <= 1.0) & (angle <= 15.001)
    eligible = close | ~close.any()
    return cost.masked_fill(~eligible, torch.inf).argmin()


def install_video_retrieval(model, observed_count, history, *, reserve_pose_slot=False):
    """Use up to four generated references and fill the eight slots with recorded views.

    Uses WorldMem's sampled FOV overlap and age penalty with actual (sparse) frame
    ticks. Keeps local context separate. If all sampled visible points have been
    covered, the next pass ranks the remaining distinct views against the full FOV.
    With reserve_pose_slot, the closest recorded camera is guaranteed a place. If
    absent, it replaces the last recorded pick after the ordinary ranking completes.
    """
    from algorithms.worldmem.df_video import generate_points_in_sphere, is_inside_fov_3d_hv

    def retrieve(current, slots, latents, poses, ticks, horizon):
        if poses.shape[1] != 1 or horizon != 1:
            raise ValueError("The video bank supports a single interactive camera at one step per action")
        # Only retrieve frames outside the rolling local-context window.
        stop = current - model.n_tokens
        if stop < slots:
            raise ValueError("Not enough distinct references outside local context")
        target = poses[current, 0]
        points = generate_points_in_sphere(10000, 30).to(poses.device) + target[:3]
        def visible(p):
            return is_inside_fov_3d_hv(points[:, None], p[:, :3], p[:, 3], p[:, 4], 52.5, 37.5).T
        # Here the upstream FOV helper's batch axis represents candidate camera views.
        # Bound the temporary point-to-camera vectors, while scoring every candidate.
        pool = torch.cat([visible(batch) for batch in poses[:stop, 0].split(128)], dim=0)
        full = visible(target[None])[0]
        mask = full.clone()
        encoded_indices = torch.arange(stop, device=poses.device)
        source = encoded_indices < observed_count
        available = torch.ones_like(source)
        recorded_count = min(observed_count, stop)
        num_generated = min(slots // 2, stop - recorded_count)
        num_recorded = min(recorded_count, slots - num_generated)
        quotas = [(source, num_recorded), (~source, slots - num_recorded)]
        age = (ticks[current, 0] - ticks[:stop, 0]) / (ticks[current, 0] - ticks[0, 0]).clamp_min(1)
        picks = []
        for category, quota in quotas:
            for _ in range(quota):
                overlap = (pool & mask).sum(dim=1) / mask.sum().clamp_min(1)
                score = (overlap - 0.2 * age).masked_fill(~(available & category), -torch.inf)
                picked = torch.argmax(score)
                picks.append(picked)
                available[picked] = False
                remainder = mask & ~pool[picked]
                mask = torch.where(remainder.any(), remainder, full)
        selected = torch.stack(picks)
        if reserve_pose_slot and num_recorded:
            nearest = nearest_recorded_view(poses[:recorded_count, 0], target)
            present = (selected[:num_recorded] == nearest).any()
            selected[num_recorded - 1] = torch.where(present, selected[num_recorded - 1], nearest)
        selected = selected.cpu().numpy()[:, None]
        history.append(selected[:, 0].tolist())
        return selected

    model._generate_condition_indices = retrieve
