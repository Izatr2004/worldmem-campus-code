"""Score novel-path rollouts from novel_rollout.py.

For each rollout directory:
  frames          number of frames
  filmed          frames whose pose the video was filmed from (within 1 block and 10 degrees): rendered as is
  generated       frames WorldMem generated (the others are rendered from the block world)
  known           mean share of known pixels in the rendered views
  seam_error      mean color difference (0-255) between the output and the rendered frame on known pixels;
                  0 when the known pixels are copied
  flicker_own     mean change between consecutive frames after following the output's own optical flow (as in
                  stability.py); lower is steadier
  flicker_unknown the same, counting only pixels WorldMem generated
  revisit_error   for pairs of frames at least 20 frames apart whose views match (within 1.5 blocks and 15
                  degrees), the mean color difference on a 27x15 grid: does the same place look the same when
                  the path comes back to it?

  python novel_eval.py RUN/rollouts/level1 RUN/rollouts/level2 ... [--json out.json]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from model import WORK_SIZE
from stability import layout_error
from video import FlowLink, small_gray, warp


def flicker(frames, link, mask=None):
    small = [cv2.resize(f, WORK_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
    grays = [small_gray(f) for f in frames]
    masks = None if mask is None else [cv2.resize(m.astype(np.uint8), WORK_SIZE, interpolation=cv2.INTER_NEAREST) > 0
                                       for m in mask]
    errors = []
    for t in range(1, len(frames)):
        source, reliable = link(grays[t], grays[t - 1])
        if masks is not None:
            reliable = reliable & masks[t]
        if reliable.mean() > 0.02:
            errors.append(np.abs(small[t] - warp(small[t - 1], source)).mean(-1)[reliable].mean())
    return float(np.mean(errors)) if errors else float("nan")


def revisit_pairs(poses, gap=20, distance=1.5, angle=15.0):
    pitch, yaw = np.radians(poses[:, 3]), np.radians(poses[:, 4])
    view = np.stack([np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)], 1)
    pairs = []
    for t in range(len(poses)):
        earlier = np.arange(0, max(0, t - gap + 1))
        if not len(earlier):
            continue
        close = np.linalg.norm(poses[earlier, :3] - poses[t, :3], axis=1) <= distance
        aligned = view[earlier] @ view[t] >= np.cos(np.radians(angle))
        match = earlier[close & aligned]
        if len(match):
            pairs.append((t, int(match[np.argmax(view[match] @ view[t])])))
    return pairs


def score(directory, link):
    data = np.load(directory / "rollout.npz")
    meta = json.loads((directory / "rollout.json").read_text())
    frames, renders, known, poses, generated = (data[k] for k in ("frames", "renders", "known", "poses", "generated"))
    unknown_generated = ~known & generated[:, None, None]
    pairs = revisit_pairs(poses)
    seam = [np.abs(frames[t].astype(np.float32) - renders[t])[known[t]].mean() for t in range(len(frames)) if known[t].any()]
    return dict(frames=len(frames), filmed=len(meta.get("filmed", [])), generated=int(generated.sum()),
                known=float(known.mean()), seam_error=float(np.mean(seam)) if seam else float("nan"),
                flicker_own=flicker(frames, link),
                flicker_unknown=flicker(frames, link, unknown_generated) if generated.any() else float("nan"),
                revisit_pairs=len(pairs),
                revisit_error=float(np.mean([layout_error(frames[a], frames[b]) for a, b in pairs])) if pairs else float("nan"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollouts", type=Path, nargs="+")
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    link = FlowLink()
    results = {str(d): score(d, link) for d in args.rollouts}
    columns = list(next(iter(results.values())))
    print("| rollout | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    for name, row in results.items():
        print(f"| {name} | " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row.values()) + " |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
