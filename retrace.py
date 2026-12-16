"""Turn an outbound camera track into a shared 10 Hz retrace path."""
import argparse
from pathlib import Path

import numpy as np


def retrace(outbound):
    out = np.asarray(outbound, np.float32)
    if out.ndim != 2 or out.shape[1] != 5 or len(out) < 2 or not np.isfinite(out).all():
        raise ValueError("Expected at least two x,y,z,pitch,yaw poses")
    inward = out[::-1].copy()
    inward[:, 4] = (inward[:, 4] + 180) % 360

    def turn(q, n):
        a = np.repeat(q[None], n - 1, axis=0)
        a[:, 4] = (q[4] + 180 * np.arange(1, n) / n) % 360
        return a

    p = np.vstack((out, turn(out[-1], 14), inward, turn(inward[-1], 15), out[:1]))
    travel = np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1)
    rotation = (np.diff(p[:, 3:], axis=0) + 180) % 360 - 180
    if abs(rotation).max() > 15.001:
        raise ValueError("Angles must change by at most 15 degrees per frame")
    a = np.zeros((len(p), 25), np.float32)
    a[1:, 11] = travel > .05
    a[1:, 15:17] = np.clip(rotation / 15, -1, 1) * [1, -1]
    return p, a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outbound", type=Path, help="N×5 float array in .npy format")
    parser.add_argument("output", type=Path, help="New path .npz")
    args = parser.parse_args()
    poses, actions = retrace(np.load(args.outbound, allow_pickle=False))
    with args.output.open("xb") as stream:
        np.savez(stream, poses=poses, actions=actions)
