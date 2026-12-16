"""Regenerate a video's camera path with WorldMem, anchored by the converted video frames, then keep walking.

Run with the upstream WorldMem checkout on PYTHONPATH. Each new frame sees the last three generated frames as
short-term context, as in WorldMem's interactive demo. Its eight memory slots are filled by view overlap from
the converted video frames ("anchors") and from older generated frames. Each frame also starts from a partly
noised image instead of pure noise. On the video's path (--strength) that image is the converted frame,
blended with the previous output carried along the input video's optical flow (--path-smooth). After the
video (--walk-strength) it is the best-matching video frame turned to the new view direction, with the
previous output, turned the same way, filling what that frame did not see.

  --anchors none --strength 1 --walk-strength 1   is the single-image setup: only the first converted frame
                                                  is known, and every frame starts from noise.
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from video import FlowLink, carry_forward, parse_commands, rotate_view, scripted_path, write_video

FOV_HALF_H, FOV_HALF_V = 105 / 2, 75 / 2  # WorldMem's retrieval frustum in degrees
CONTEXT = 3  # WorldMem's n_tokens: recent frames attended directly


def load_worldmem(config, weights, device, half):
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))  # imported by WorldMem, unused at inference
    import torchvision.io
    if not hasattr(torchvision.io, "read_video"):  # removed in torchvision 0.26; imported but not called
        torchvision.io.read_video = None
    from omegaconf import OmegaConf
    from algorithms.worldmem import WorldMemMinecraft
    cfg = OmegaConf.load(config)
    if half:
        # fp16 parameters halve the 4.7 GB footprint so the model fits a 6 GB GPU. Building the model in fp32
        # first needs 4.7 GB of free RAM: with 2-4 GB free, Windows failed the allocation (an access violation
        # in nn.Linear). So the model is built in fp16, on the GPU when there is one, and then given the dtypes
        # an fp32 build halved afterwards would have: fp16 weights in the diffusion model and the VAE, fp32
        # everywhere else. Buffers such as the noise schedule (computed in float64) stay fp32, because
        # cumulative alphas near 1 round badly in fp16.
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        try:
            with torch.device(device if torch.device(device).type == "cuda" else "cpu"):
                model = WorldMemMinecraft(cfg)
        finally:
            torch.set_default_dtype(previous)
        for name, param in model.named_parameters():
            half_weight = name.startswith(("diffusion_model.", "vae."))
            param.data = param.data.to(torch.float16 if half_weight else torch.float32)
        for buffer in model.buffers():
            if buffer.is_floating_point():
                buffer.data = buffer.data.float()
    else:
        model = WorldMemMinecraft(cfg)
    for module, name in [(model.diffusion_model, "diffusion_only.ckpt"), (model.vae, "vae_only.ckpt"),
                         (model.pose_prediction_model, "pose_prediction_model_only.ckpt")]:
        state = torch.load(Path(weights) / name, map_location="cpu", weights_only=True, mmap=True)
        module.load_state_dict(state["state_dict"], strict=True)
        del state
    return model.to(device).eval()


class Retriever:
    """WorldMem's memory selection, extended with fixed anchor frames.

    Points sampled within 30 blocks of the new camera are tested against each frame's view frustum. Frames
    are picked greedily by how many still-uncovered points they see. Older generated frames lose up to 0.2,
    as in WorldMem; anchors come from the real video and lose nothing for age. Once the view is covered,
    the remaining slots go to the frames with the largest plain overlap."""

    def __init__(self, device):
        from algorithms.worldmem.df_video import generate_points_in_sphere, is_inside_fov_3d_hv
        self.offsets = generate_points_in_sphere(10000, 30).to(device)
        self.in_view = is_inside_fov_3d_hv
        self.half_h = torch.tensor(FOV_HALF_H, device=device)
        self.half_v = torch.tensor(FOV_HALF_V, device=device)

    def select(self, pose, candidates, penalty, slots=8):
        """pose (5,), candidates (M, 5), penalty (M,). Returns `slots` row numbers of candidates, and each
        candidate's fraction of the new view that it also sees."""
        points = (self.offsets + pose[:3])[:, None]
        target = self.in_view(points, pose[None, :3], pose[3:4], pose[4:5], self.half_h, self.half_v)[:, 0]
        seen = self.in_view(points.expand(-1, len(candidates), -1), candidates[:, :3], candidates[:, 3],
                            candidates[:, 4], self.half_h, self.half_v).T
        total = target.sum().clamp(min=1)
        plain = (seen & target).sum(1) / total
        uncovered, chosen = target.clone(), []
        for _ in range(min(slots, len(candidates))):
            score = (seen & uncovered).sum(1) / total + 0.1 * plain + penalty
            if chosen:
                score[chosen] = -1e9
            best = int(score.argmax())
            chosen.append(best)
            uncovered &= ~seen[best]
        # With fewer frames than slots, repeat the best one, as WorldMem pads with its first frame.
        return chosen + chosen[:1] * (slots - len(chosen)), plain.cpu().numpy()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("memory", type=Path, help="memory.npz from convert_video.py")
    p.add_argument("output", type=Path, help="New output directory")
    p.add_argument("--config", type=Path, required=True, help="WorldMem configurations/huggingface.yaml")
    p.add_argument("--weights", type=Path, required=True, help="Directory with the three official .ckpt files")
    p.add_argument("--anchors", choices=["video", "none"], default="video")
    p.add_argument("--strength", type=float, default=0.6,
                   help="On the video path, fraction of denoising run from the noised starting image; 1 starts "
                        "from pure noise")
    p.add_argument("--path-smooth", type=float, default=0.5,
                   help="Largest weight of the previous output, moved along the video's optical flow, in the "
                        "starting image on the path (0 uses the converted frame alone)")
    p.add_argument("--walk-strength", type=float, default=0.75,
                   help="After the video, fraction of denoising run from a starting image made by turning the "
                        "best-matching video frame (and the previous output) to the new view; 1 is pure noise")
    p.add_argument("--explore", default="f*6,l*8,f*16",
                   help="Commands after the video: f forward, l/r turn 15 degrees, s stand")
    p.add_argument("--frames", type=int, help="Use only the first N video frames")
    p.add_argument("--steps", type=int, default=20, help="Denoising steps for a frame started from pure noise")
    p.add_argument("--half", action="store_true", help="Store weights in fp16 (needed below about 10 GB)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not (0 < args.strength <= 1 and 0 < args.walk_strength <= 1 and 0 <= args.path_smooth < 1):
        p.error("--strength and --walk-strength must be in (0, 1], --path-smooth in [0, 1)")
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    data = np.load(args.memory)
    video, converted, path_poses, path_actions = data["video"], data["frames"], data["poses"], data["actions"]
    if args.frames:
        video, converted, path_poses, path_actions = (a[:args.frames] for a in (video, converted, path_poses, path_actions))
    hfov = float(data["hfov"])
    flow = FlowLink()
    path_len = len(converted)
    velocity = float(np.linalg.norm(path_poses[-1, [0, 2]] - path_poses[-2, [0, 2]]))
    walk_poses, walk_actions = scripted_path(path_poses[-1], parse_commands(args.explore), velocity)
    poses = np.concatenate([path_poses, walk_poses.reshape(-1, 5)])
    actions = np.concatenate([path_actions, walk_actions.reshape(-1, 25)])

    print("Building WorldMem", flush=True)
    model = load_worldmem(args.config, args.weights, device, args.half)
    from algorithms.worldmem.df_video import euler_to_camera_to_world_matrix
    diffusion = model.diffusion_model
    model.sampling_timesteps = diffusion.sampling_timesteps = args.steps
    dtype = torch.float16 if args.half else torch.float32
    autocast = torch.autocast("cuda", dtype=torch.float16)
    retriever = Retriever(device)

    def encode(frames):
        x = torch.from_numpy(frames).float().div(255).permute(0, 3, 1, 2)
        with autocast:
            return torch.cat([model.encode(x[i:i + 1][None].to(device, dtype)).float().cpu() for i in range(len(x))])

    use_video = args.anchors == "video" or args.strength < 1
    converted_latents = encode(converted) if use_video else encode(converted[:1])
    first = converted_latents[:1]

    # Memory layout: anchors, then history (three copies of the first converted frame, then generated
    # frames). Frame indices put video frame k and generated frame k at the same time, k + CONTEXT.
    pose_t = torch.from_numpy(poses).float().to(device)
    c2w_t = euler_to_camera_to_world_matrix(pose_t[:, None])  # (T, 1, 4, 4)
    anchors = list(range(path_len)) if args.anchors == "video" else []
    lat = [converted_latents[k:k + 1] for k in anchors] + [first] * CONTEXT
    mem_pose = [pose_t[k:k + 1] for k in anchors] + [pose_t[:1]] * CONTEXT
    mem_c2w = [c2w_t[k:k + 1] for k in anchors] + [c2w_t[:1]] * CONTEXT
    mem_action = [torch.zeros(1, 25, device=device)] * (len(anchors) + CONTEXT)
    mem_idx = [k + CONTEXT for k in anchors] + list(range(CONTEXT))
    real_steps = torch.linspace(-1, diffusion.timesteps - 1, args.steps + 1).long()
    frames_dir = args.output / "frames"
    frames_dir.mkdir()
    outputs, retrieved = [], []
    t0 = time.monotonic()
    for t in range(len(poses)):
        on_path = t < path_len
        curr = len(lat)

        # Memory candidates: every anchor, and generated frames older than the context window.
        rows = list(range(len(anchors)))
        penalty = [0.0] * len(anchors)
        for i in range(len(anchors), curr - CONTEXT):
            rows.append(i)
            penalty.append(-0.2 * (t + CONTEXT - mem_idx[i]) / (t + CONTEXT))
        if not rows:  # first frame without anchors: only the seed copies exist
            rows, penalty = list(range(curr)), [0.0] * curr
        chosen, overlap = retriever.select(pose_t[t], torch.cat([mem_pose[i] for i in rows]),
                                           torch.tensor(penalty, device=device))
        memory = torch.tensor([rows[j] for j in chosen])[:, None]
        retrieved.append([("A" if rows[j] < len(anchors) else "G") + str(mem_idx[rows[j]] - CONTEXT) for j in chosen])

        # Starting image. On the path: the converted frame, blended with the previous output carried along
        # the input video's optical flow. After the video: the best-overlapping video frame turned to the
        # new view, with the previous output turned the same way filling the rest. Otherwise pure noise.
        level, latent = args.steps, None
        if on_path and args.strength < 1:
            level = round(args.strength * args.steps)
            if args.path_smooth > 0 and t > 0:
                link_args = flow(cv2.cvtColor(video[t], cv2.COLOR_RGB2GRAY), cv2.cvtColor(video[t - 1], cv2.COLOR_RGB2GRAY))
                guess = carry_forward(outputs[-1], converted[t], *link_args, args.path_smooth)
                latent = encode(np.rint(guess).astype(np.uint8)[None])
            else:
                latent = converted_latents[t:t + 1]
        elif not on_path and args.walk_strength < 1:
            level = round(args.walk_strength * args.steps)
            guess, _ = rotate_view(outputs[-1], poses[t - 1], poses[t], hfov)
            best = max((j for j in range(len(rows)) if rows[j] < len(anchors)), key=lambda j: overlap[j], default=None)
            if best is not None and overlap[best] >= 0.5:
                view, seen = rotate_view(converted[anchors[rows[best]]], poses[anchors[rows[best]]], poses[t], hfov)
                guess = np.where(seen[..., None], view, guess)
            latent = encode(guess[None])
        noise = torch.randn_like(first).clamp(-model.clip_noise, model.clip_noise)
        if latent is None:
            start = noise
        else:
            alpha = diffusion.alphas_cumprod[real_steps[level]].float().cpu()
            start = alpha.sqrt() * latent + (1 - alpha).sqrt() * noise

        xs = torch.cat(lat + [start])
        xs = torch.cat([xs, xs[memory, [0]]])
        conditions = torch.cat(mem_action + [torch.from_numpy(actions[t:t + 1]).to(device)])[:, None]
        pose_cond = torch.cat(mem_pose + [pose_t[t:t + 1]])[:, None]
        c2w = torch.cat(mem_c2w + [c2w_t[t:t + 1]])
        frame_idx = torch.tensor(mem_idx + [t + CONTEXT], device=device)[:, None]
        window = max(len(anchors), curr - CONTEXT)
        cond, pose_in, idx_in = model._prepare_conditions(window, curr, 1, conditions, pose_cond, c2w, frame_idx,
                                                          memory, image_width=640, image_height=360)
        schedule = np.arange(level, -1, -1)[:, None]
        with autocast:
            for m in range(level):
                lo, hi = model._prepare_noise_levels(schedule, m, curr, 1, model.memory_condition_length)
                xs[window:] = diffusion.sample_step(xs[window:].to(device, dtype), cond.to(dtype), pose_in.to(dtype),
                                                    lo[window:], hi[window:], current_frame=curr, mode="validation",
                                                    reference_length=model.memory_condition_length,
                                                    frame_idx=idx_in).float().cpu()
            new = xs[curr:curr + 1]
            rgb = model.decode(new.to(device, dtype)).float()[0, 0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(rgb).all():
            raise RuntimeError(f"Frame {t} is not finite")
        frame = np.rint(rgb * 255).astype(np.uint8)
        Image.fromarray(frame).save(frames_dir / f"{t:03d}.png")
        outputs.append(frame)
        lat.append(new)
        mem_pose.append(pose_t[t:t + 1])
        mem_c2w.append(c2w_t[t:t + 1])
        mem_action.append(torch.from_numpy(actions[t:t + 1]).to(device))
        mem_idx.append(t + CONTEXT)
        if t == 0 or (t + 1) % 10 == 0:
            rate = (time.monotonic() - t0) / (t + 1)
            print(f"Frame {t + 1}/{len(poses)} ({'video path' if on_path else 'walk'}), {rate:.1f}s per frame, "
                  f"memory {retrieved[-1]}", flush=True)

    outputs = np.stack(outputs)
    write_video(outputs, args.output / "walk.mp4")
    np.savez_compressed(args.output / "rollout.npz", frames=outputs, poses=poses, actions=actions, path_frames=path_len)
    meta = dict(memory=str(args.memory), anchors=args.anchors, strength=args.strength, path_smooth=args.path_smooth,
                walk_strength=args.walk_strength, explore=args.explore,
                path_frames=path_len, walk_frames=len(poses) - path_len, steps=args.steps, half=args.half,
                seed=args.seed, seconds_per_frame=(time.monotonic() - t0) / len(poses),
                gpu=torch.cuda.get_device_name(0), peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9,
                retrieved=retrieved)
    (args.output / "rollout.json").write_text(json.dumps(meta, indent=1))
    print(f"Wrote {len(outputs)} frames to {args.output}", flush=True)


if __name__ == "__main__":
    main()
