"""Check route construction, memory selection and return guidance on CPU."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from retrace import retrace

sys.path.insert(0, str(Path(__file__).resolve().parent / "pose_memory"))
import diffusion as wm
from guidance import prior, stabilize
from run import load_path, validate_bank


def check():
    outbound = np.zeros((111, 5), np.float32)
    outbound[:, 2] = np.arange(111) * .2
    poses, actions = retrace(outbound)
    assert len(poses) == 250 and actions.shape == (250, 25)
    np.testing.assert_array_equal(poses[124:235, :3], outbound[::-1, :3])
    np.testing.assert_array_equal(poses[0], poses[-1])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "path.npz"
        np.savez(path, poses=poses, actions=actions)
        load_path(path)

    n = 16
    latents = np.ones((n, 1, 16, 18, 32), np.float32)
    bank = [latents, actions[:n, None], poses[:n, None],
            np.tile(np.eye(4, dtype=np.float32), (n, 1, 1, 1)), np.arange(n)[:, None]]
    validate_bank(bank)
    _, ids = wm.context(bank, 12)
    assert sorted(ids.tolist()) == list(range(n))
    np.testing.assert_array_equal(ids[-3:], [6, 9, 12])
    assert wm.key(poses[0]) == wm.key(poses[0] + [0, 0, 0, 0, 360])

    cache = (poses[:n], latents)
    target, weight, _ = prior(bank, cache, poses[0], "bridge")
    np.testing.assert_array_equal(target, latents[0])
    assert weight == .95
    query = poses[50]
    target, weight, meta = prior(bank, cache, query, "bridge")
    seen = {wm.key(query): (50, latents[0] * 2)}
    returned, weight, meta = stabilize(query, None, target, weight, meta, seen)
    np.testing.assert_array_equal(returned, latents[0] * 2)
    assert weight == .9 and meta["return_to"] == 50
    print("Passed camera, context, recorded-view and revisit checks")


if __name__ == "__main__":
    check()
