"""Measure how stable converted videos and generated walks are, and optionally write a comparison video.

Flicker is the mean absolute RGB change (0-255) per pixel between consecutive frames after the previous frame
is moved along the optical flow, counting only pixels where flow is reliable. "Video motion" takes the flow
from the input video, so the output must also move like the video. "Own motion" takes the flow from the
output itself. Drift is the mean color error on a 15x27 grid (about 12 px cells) against the converted video
frame seen from the same camera. Revisit error compares walk frames with path frames whose view is within
15 degrees and 3 blocks: against the converted video, and against the rollout's own path frames.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from model import WORK_SIZE
from video import FlowLink, small_gray, warp, write_video

GRID = (27, 15)  # cv2 (width, height)


def flicker(frames, guide, link):
    """Mean warped change between consecutive frames, using optical flow computed on `guide` frames."""
    small = [cv2.resize(f, WORK_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
    grays = [small_gray(f) for f in guide]
    errors = []
    for t in range(1, len(frames)):
        source, reliable = link(grays[t], grays[t - 1])
        if reliable.mean() > 0.05:
            errors.append(np.abs(small[t] - warp(small[t - 1], source)).mean(-1)[reliable].mean())
    return float(np.mean(errors)) if errors else float("nan")


def layout_error(a, b):
    grid_a = cv2.resize(a, GRID, interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(grid_a - cv2.resize(b, GRID, interpolation=cv2.INTER_AREA)).mean())


def revisits(walk_poses, path_poses, max_angle=15, max_distance=3):
    """Pairs (walk frame, path frame) whose views nearly match; the closest yaw wins."""
    pairs = []
    for w, pose in enumerate(walk_poses):
        yaw = np.abs((path_poses[:, 4] - pose[4] + 180) % 360 - 180)
        pitch = np.abs((path_poses[:, 3] - pose[3] + 180) % 360 - 180)
        near = np.linalg.norm(path_poses[:, :3] - pose[:3], axis=1) <= max_distance
        ok = np.flatnonzero((yaw <= max_angle) & (pitch <= max_angle) & near)
        if len(ok):
            pairs.append((w, int(ok[np.argmin(yaw[ok])])))
    return pairs


def label(frame, text):
    frame = frame.copy()
    cv2.rectangle(frame, (0, 0), (12 + 11 * len(text), 30), (0, 0, 0), -1)
    cv2.putText(frame, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("memory", type=Path, help="memory.npz from convert_video.py")
    p.add_argument("rollouts", type=Path, nargs="*", help="Output directories of video_rollout.py")
    p.add_argument("--names", nargs="*", help="Names for the rollouts, in order")
    p.add_argument("--video", type=Path, help="Write a side-by-side MP4: input, converted, then each rollout")
    p.add_argument("--json", type=Path, help="Also write the results here")
    args = p.parse_args()
    names = args.names or [r.name for r in args.rollouts]
    if len(names) != len(args.rollouts):
        p.error("Give one name per rollout")

    data = np.load(args.memory)
    video, converted, path_poses = data["video"], data["frames"], data["poses"]
    link = FlowLink()
    results = {"input video": dict(flicker_video=flicker(video, video, link)),
               "converted video": dict(flicker_video=flicker(converted, video, link),
                                       flicker_own=flicker(converted, converted, link))}
    rollouts = []
    for name, directory in zip(names, args.rollouts):
        run = np.load(directory / "rollout.npz")
        frames, poses, n = run["frames"], run["poses"], int(run["path_frames"])
        if n > len(video) or not np.allclose(poses[:n], path_poses[:n], atol=1e-4):
            raise ValueError(f"{directory} was not generated from {args.memory}")
        rollouts.append((name, frames, n))
        drift = [layout_error(frames[t], converted[t]) for t in range(n)]
        row = dict(flicker_video=flicker(frames[:n], video[:n], link), flicker_own=flicker(frames[:n], frames[:n], link),
                   drift_mean=float(np.mean(drift)), drift_last_10=float(np.mean(drift[-10:])))
        if len(frames) > n:
            pairs = revisits(poses[n:], poses[:n])
            row.update(walk_flicker_own=flicker(frames[n - 1:], frames[n - 1:], link), revisit_frames=len(pairs))
            if pairs:
                row["revisit_vs_video"] = float(np.mean([layout_error(frames[n + w], converted[k]) for w, k in pairs]))
                row["revisit_vs_own_path"] = float(np.mean([layout_error(frames[n + w], frames[k]) for w, k in pairs]))
        results[name] = row

    columns = ["flicker_video", "flicker_own", "drift_mean", "drift_last_10", "walk_flicker_own",
               "revisit_frames", "revisit_vs_video", "revisit_vs_own_path"]
    print("| | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    for name, row in results.items():
        cells = [("" if c not in row else f"{row[c]:.0f}" if c == "revisit_frames" else f"{row[c]:.2f}") for c in columns]
        print(f"| {name} | " + " | ".join(cells) + " |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))

    if args.video:
        length = max([len(video)] + [len(f) for _, f, _ in rollouts])
        blank = np.zeros_like(video[0])
        panels = [("Input video", video), ("Converted frames", converted)] + [(name, f) for name, f, _ in rollouts]
        columns_n = 2
        grid = []
        for t in range(length):
            tiles = []
            for title, frames in panels:
                if t < len(frames):
                    tiles.append(label(frames[t], title if t < len(video) else f"{title}: walk after video"))
                else:
                    tiles.append(label(blank, f"{title}: video ended"))
            while len(tiles) % columns_n:
                tiles.append(blank)
            rows = [np.concatenate(tiles[i:i + columns_n], 1) for i in range(0, len(tiles), columns_n)]
            grid.append(np.concatenate(rows, 0))
        write_video(grid, args.video)
        print(f"Wrote {args.video}")


if __name__ == "__main__":
    main()
