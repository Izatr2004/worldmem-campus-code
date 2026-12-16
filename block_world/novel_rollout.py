"""Walk a new camera path through the block world; WorldMem fills only what the world does not know.

For each frame of a path from novel_path.py:
  1. Render the block world from the new pose, with the mask of known pixels (blockworld.render).
  2. If the pose is one the video was filmed from (within --near blocks and --near-angle degrees of an input
     pose), or at least --direct of the pixels are known (default 0.97), the rendered frame is the output.
     Nothing is generated, so the frame agrees exactly with every other view of the world.
  3. Otherwise WorldMem generates the frame. Its memory holds the block world rendered along the video's path
     (anchors: replay.npz from blockworld.py) and the frames output so far; its context is the last three
     output frames. The frame starts from the rendered frame, with the previous output turned to the new view
     filling the unknown part, noised to --strength. At every denoising step the known part of the latent is
     reset to the rendered frame's latent at the current noise level (masked guidance, as in RePaint), so the
     generated part has to fit around it. Finally the known pixels are copied from the rendered frame with a
     --feather pixel seam.

If no frame needs WorldMem, it is not loaded and no GPU is needed. Run with the WorldMem checkout on
PYTHONPATH, like video_rollout.py.

  --direct 2      sends every frame through WorldMem (still guided)
  --guidance off  lets WorldMem redraw the known part too (the rendered frame is then only the starting image)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from blockworld import find_hud, load_hud, load_world, render_many, sheet

MAGENTA = np.array([200, 0, 200])


def view_direction(poses):
    pitch, yaw = np.radians(poses[:, 3]), np.radians(poses[:, 4])
    return np.stack([np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)], 1)


def filmed_poses(poses, input_poses, distance=1.0, angle=10.0):
    """Whether each pose is within `distance` blocks and `angle` degrees of view direction of an input pose."""
    near = np.linalg.norm(poses[:, None, :3] - input_poses[None, :, :3], axis=-1) <= distance
    cosine = view_direction(poses) @ view_direction(input_poses).T
    return (near & (cosine >= np.cos(np.radians(angle)))).any(1)


def latent_mask(known, shape, threshold=0.95):
    """Latent cells whose pixels are (almost) all known; shape is the latent's (height, width)."""
    fraction = cv2.resize(known.astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA)
    return fraction >= threshold


def seam(known, feather):
    """Weight of the rendered frame per pixel: 1 well inside the known area, fading to 0 at its edge."""
    if feather <= 0:
        return known.astype(np.float32)
    inner = cv2.erode(known.astype(np.uint8), np.ones((2 * feather + 1,) * 2, np.uint8))
    return np.minimum(cv2.GaussianBlur(inner.astype(np.float32), (0, 0), feather / 2), known)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="Directory with world.npz and replay.npz from blockworld.py")
    p.add_argument("path", type=Path, help="A path .npz from novel_path.py")
    p.add_argument("output", type=Path, help="New output directory")
    p.add_argument("--config", type=Path, help="WorldMem configurations/huggingface.yaml (needed if any frame is generated)")
    p.add_argument("--weights", type=Path, help="Directory with WorldMem's three .ckpt files")
    p.add_argument("--direct", type=float, default=0.97, help="Known fraction at which the rendered frame is output as is")
    p.add_argument("--near", type=float, default=1.0, help="Distance in blocks within which a pose counts as filmed")
    p.add_argument("--near-angle", type=float, default=10.0, help="View angle in degrees within which a pose counts as filmed")
    p.add_argument("--guidance", choices=["on", "off"], default="on")
    p.add_argument("--strength", type=float, default=0.85,
                   help="Fraction of the denoising run from the starting image; 1 starts from pure noise")
    p.add_argument("--fill", choices=["previous", "render"], default="previous",
                   help="What fills the unknown part of each starting image: the previous output turned to the new "
                        "view, or the block world as rendered (faces the video never saw, and the void)")
    p.add_argument("--feather", type=int, default=6, help="Width in pixels of the seam between rendered and generated")
    p.add_argument("--start", type=int, default=0, help="Start at this frame of the path")
    p.add_argument("--frames", type=int, help="Use only N frames of the path")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--half", action="store_true", help="Store WorldMem's weights in fp16 (needed below about 10 GB)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hud", type=Path, default=find_hud())
    p.add_argument("--ss", type=int, default=2, help="Supersampling per axis when rendering")
    p.add_argument("--hfov", type=float,
                   help="Render the path and WorldMem's anchors at this horizontal field of view in degrees instead "
                        "of the video's. WorldMem was trained on Minecraft's default, 70 degrees vertical, which is "
                        "102 degrees horizontal at 16:9; its pose embedding assumes about 110.")
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    if not 0 < args.strength <= 1:
        p.error("--strength must be in (0, 1]")
    args.output.mkdir(parents=True, exist_ok=False)

    world = load_world(args.run / "world.npz")
    video_hfov = world["hfov"]
    if args.hfov:
        world["hfov"] = args.hfov  # render() and rotate_view() read it from here
    replay = np.load(args.run / "replay.npz")
    route = np.load(args.path)
    poses, actions = route["poses"], route["actions"]
    end = None if args.frames is None else args.start + args.frames
    poses, actions = poses[args.start:end], actions[args.start:end]
    hud = load_hud(args.hud)
    renders, known, _ = render_many(world, poses, hud, args.ss, args.workers)
    coverage = known.reshape(len(known), -1).mean(1)
    filmed = filmed_poses(poses, replay["input_poses"], args.near, args.near_angle)
    generate = (coverage < args.direct) & ~filmed
    anchor_frames = replay["frames"]
    if generate.any() and world["hfov"] != video_hfov:
        anchor_frames, _, _ = render_many(world, replay["poses"], hud, args.ss, args.workers)
    print(f"{len(poses)} frames: {filmed.sum()} filmed from about the same pose, {generate.sum()} need WorldMem",
          flush=True)

    # Heavy imports after rendering: render workers re-import this file on Windows.
    from video import rotate_view, write_video
    outputs = []
    meta = dict(run=str(args.run), path=str(args.path), start=args.start, frames=len(poses), hfov=world["hfov"],
                direct=args.direct, guidance=args.guidance,
                strength=args.strength, fill=args.fill, feather=args.feather, steps=args.steps, half=args.half, seed=args.seed,
                coverage=[round(float(c), 4) for c in coverage], filmed=np.flatnonzero(filmed).tolist(),
                generated=np.flatnonzero(generate).tolist())
    t0 = time.monotonic()
    if not generate.any():
        outputs = list(renders)
    else:
        import torch
        torch.set_grad_enabled(False)  # inference only: with gradients on, each DiT block keeps ~320 MB
        from video_rollout import CONTEXT, Retriever, load_worldmem
        if args.config is None or args.weights is None:
            p.error("--config and --weights are needed: some frames must be generated")
        device = torch.device("cuda")
        torch.manual_seed(args.seed)
        print("Building WorldMem", flush=True)
        model = load_worldmem(args.config, args.weights, device, args.half)
        from algorithms.worldmem.df_video import euler_to_camera_to_world_matrix
        diffusion = model.diffusion_model
        model.sampling_timesteps = diffusion.sampling_timesteps = args.steps
        dtype = torch.float16 if args.half else torch.float32
        autocast = torch.autocast("cuda", dtype=torch.float16)
        retriever = Retriever(device)
        real_steps = torch.linspace(-1, diffusion.timesteps - 1, args.steps + 1).long()

        def encode(frames):
            x = torch.from_numpy(np.asarray(frames)).float().div(255).permute(0, 3, 1, 2)
            with autocast:
                return torch.cat([model.encode(x[i:i + 1][None].to(device, dtype)).float().cpu() for i in range(len(x))])

        def alpha(level):
            return diffusion.alphas_cumprod[real_steps[level]].float().cpu()

        # Memory: the world rendered along the video's path (anchors), then three copies of the first frame's
        # render as the starting context, then every output frame. As in video_rollout.py, anchor k and path
        # frame t sit at times k + CONTEXT and t + CONTEXT.
        anchor_poses = replay["poses"].astype(np.float32)
        anchors = len(anchor_frames)
        first = encode(renders[:1])
        lat = list(encode(anchor_frames).split(1)) + [first] * CONTEXT
        all_poses = torch.from_numpy(np.concatenate([anchor_poses, poses]).astype(np.float32)).to(device)
        all_c2w = euler_to_camera_to_world_matrix(all_poses[:, None])
        mem_pose = [all_poses[k:k + 1] for k in range(anchors)] + [all_poses[anchors:anchors + 1]] * CONTEXT
        mem_c2w = [all_c2w[k:k + 1] for k in range(anchors)] + [all_c2w[anchors:anchors + 1]] * CONTEXT
        mem_action = [torch.zeros(1, 25, device=device)] * (anchors + CONTEXT)
        mem_idx = [k + CONTEXT for k in range(anchors)] + list(range(CONTEXT))
        mem_render = [True] * (anchors + CONTEXT)  # rendered frames are exact and are not penalized for age
        retrieved = []
        for t in range(len(poses)):
            pose_t = all_poses[anchors + t:anchors + t + 1]
            c2w_t = all_c2w[anchors + t:anchors + t + 1]
            action_t = torch.from_numpy(actions[t:t + 1]).float().to(device)
            if not generate[t]:
                frame = renders[t]
                new = encode(frame[None])
            else:
                curr = len(lat)
                rows, penalty = [], []
                for i in range(curr - CONTEXT):
                    rows.append(i)
                    penalty.append(0.0 if mem_render[i] else -0.2 * (t + CONTEXT - mem_idx[i]) / (t + CONTEXT))
                chosen, _ = retriever.select(pose_t[0], torch.cat([mem_pose[i] for i in rows]),
                                             torch.tensor(penalty, device=device))
                memory = torch.tensor([rows[j] for j in chosen])[:, None]
                retrieved.append([t] + [("A" if rows[j] < anchors else "O") + str(mem_idx[rows[j]] - CONTEXT)
                                        for j in chosen])

                # Starting image: the rendered frame, with the unknown part filled by the previous output turned
                # to this view (--fill previous; the first frame starts from noise) or left as the world draws it
                # (--fill render).
                start_image = renders[t]
                if outputs and args.fill == "previous":
                    turned, _ = rotate_view(outputs[-1], poses[t - 1], poses[t], world["hfov"])
                    start_image = np.where(known[t][..., None], renders[t], turned)
                known_latent = encode(start_image[None]) if args.guidance == "off" else encode(renders[t][None])
                start_latent = encode(start_image[None])
                from_image = bool(outputs) or args.fill == "render"
                level = max(1, round(args.strength * args.steps)) if from_image else args.steps
                noise = torch.randn_like(first).clamp(-model.clip_noise, model.clip_noise)
                start = alpha(level).sqrt() * start_latent + (1 - alpha(level)).sqrt() * noise if from_image else noise
                mask = torch.from_numpy(latent_mask(known[t], tuple(first.shape[-2:])))

                xs = torch.cat(lat + [start])
                xs = torch.cat([xs, xs[memory, [0]]])
                conditions = torch.cat(mem_action + [action_t])[:, None]
                pose_cond = torch.cat(mem_pose + [pose_t])[:, None]
                c2w = torch.cat(mem_c2w + [c2w_t])
                frame_idx = torch.tensor(mem_idx + [t + CONTEXT], device=device)[:, None]
                window = max(anchors, curr - CONTEXT)
                cond, pose_in, idx_in = model._prepare_conditions(window, curr, 1, conditions, pose_cond, c2w,
                                                                  frame_idx, memory, image_width=640, image_height=360)
                schedule = np.arange(level, -1, -1)[:, None]
                with autocast:
                    for m in range(level):
                        lo, hi = model._prepare_noise_levels(schedule, m, curr, 1, model.memory_condition_length)
                        xs[window:] = diffusion.sample_step(
                            xs[window:].to(device, dtype), cond.to(dtype), pose_in.to(dtype), lo[window:], hi[window:],
                            current_frame=curr, mode="validation", reference_length=model.memory_condition_length,
                            frame_idx=idx_in).float().cpu()
                        if args.guidance == "on":
                            k = level - m - 1  # noise level the current frame has just reached
                            target = known_latent if k == 0 else alpha(k).sqrt() * known_latent + (1 - alpha(k)).sqrt() * noise
                            xs[curr:curr + 1] = torch.where(mask, target, xs[curr:curr + 1])
                    new = xs[curr:curr + 1].clone()
                    rgb = model.decode(new.to(device, dtype)).float()[0, 0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                if not np.isfinite(rgb).all():
                    raise RuntimeError(f"Frame {t} is not finite")
                generated = np.rint(rgb * 255).astype(np.float32)
                weight = seam(known[t], args.feather)[..., None]
                frame = np.rint(weight * renders[t] + (1 - weight) * generated).astype(np.uint8)
                if args.feather > 0:
                    new = encode(frame[None])  # memory and context hold what was output
            outputs.append(frame)
            lat.append(new)
            mem_pose.append(pose_t)
            mem_c2w.append(c2w_t)
            mem_action.append(action_t)
            mem_idx.append(t + CONTEXT)
            mem_render.append(not generate[t])
            if t == 0 or (t + 1) % 10 == 0:
                rate = (time.monotonic() - t0) / (t + 1)
                print(f"Frame {t + 1}/{len(poses)}, known {coverage[t]:.0%}, "
                      f"{'generated' if generate[t] else 'rendered'}, {rate:.1f}s per frame", flush=True)
        meta.update(retrieved=retrieved, gpu=torch.cuda.get_device_name(0),
                    peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)

    outputs = np.stack(outputs)
    frames_dir = args.output / "frames"
    frames_dir.mkdir()
    for t, frame in enumerate(outputs):
        Image.fromarray(frame).save(frames_dir / f"{t:03d}.png")
    write_video(outputs, args.output / "walk.mp4")
    marked = np.where(known[..., None], renders, (renders * 0.3 + MAGENTA * 0.7).astype(np.uint8))
    write_video(np.concatenate([marked, outputs], 2), args.output / "compare.mp4")
    picks = np.linspace(0, len(poses) - 1, 6).round().astype(int)
    Image.fromarray(sheet([marked, outputs], ["world (unknown magenta)", "output"], picks)).save(
        args.output / "preview.jpg", quality=90)
    np.savez_compressed(args.output / "rollout.npz", frames=outputs, renders=renders, known=known, poses=poses,
                        actions=actions, generated=generate)
    meta["seconds_per_frame"] = (time.monotonic() - t0) / len(poses)
    (args.output / "rollout.json").write_text(json.dumps(meta, indent=1))
    print(f"Wrote {len(outputs)} frames to {args.output}", flush=True)


if __name__ == "__main__":
    main()
