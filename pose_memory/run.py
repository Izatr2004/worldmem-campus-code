"""Run an out-and-back walk from a bank of encoded or translated frames."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import diffusion as wm
from walk import audit, predict, sequence
from worldmem_video_bank import MEMORY_NAMES, encode_video_bank


def load_path(path):
    with np.load(path, allow_pickle=False) as route:
        poses = route["poses"].astype(np.float32)
        actions = route["actions"].astype(np.float32)
    if poses.shape != (len(poses), 5) or actions.shape != (len(poses), 25):
        raise ValueError("Expected N×5 poses and N×25 actions")
    if not np.isfinite(poses).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite path")
    keys = [wm.key(pose) for pose in poses]
    if len(keys) < 3 or keys[0] != keys[-1] or len(set(keys[:-1])) != len(keys) - 1:
        raise ValueError("Use a closed path with distinct intermediate camera poses")
    return poses, actions


def validate_bank(bank):
    n = len(bank[0])
    if n < 11:
        raise ValueError("Need at least 3 context frames and 8 memory frames")
    shapes = [(n, 1, 16, 18, 32), (n, 1, 25), (n, 1, 5), (n, 1, 4, 4), (n, 1)]
    for key, array, shape in zip(MEMORY_NAMES, bank, shapes):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Expected finite {key} with shape {shape}")
        if key != "frame_ticks" and array.dtype != np.float32:
            raise ValueError(f"Expected float32 for {key}")
    if np.any(np.diff(bank[-1][:, 0]) <= 0):
        raise ValueError("Observation times must increase")


def align_cameras(bank, path):
    """Use the calibrated observation poses in the same coordinates as the walk."""
    from algorithms.worldmem.df_video import euler_to_camera_to_world_matrix

    records = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    if records.shape != (len(bank[0]), 6):
        raise ValueError("Expected one tick,x,y,z,pitch,yaw row per observation")
    np.testing.assert_array_equal(records[:, 0], bank[-1][:, 0])
    bank[2] = np.ascontiguousarray(records[:, None, 1:])
    bank[3] = euler_to_camera_to_world_matrix(torch.from_numpy(bank[2])).numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bank", type=Path, help="Encoded observation NPZ")
    source.add_argument("--manifest", type=Path, help="Translated RGB frame manifest")
    parser.add_argument("--path", type=Path, required=True, help="Poses and actions NPZ")
    parser.add_argument("--cameras", type=Path, help="Optional aligned observation CSV")
    parser.add_argument("--config", type=Path, help="WorldMem configurations/huggingface.yaml")
    parser.add_argument("--weights", type=Path, help="Directory with all three WorldMem checkpoints")
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--audit", action="store_true", help="Check an encoded bank and route on CPU")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    poses, actions = load_path(args.path)
    if args.audit and args.manifest:
        parser.error("--audit requires --bank")
    if not args.audit:
        if not all((args.output, args.config, args.weights)):
            parser.error("Generation requires --output, --config and --weights")
        if args.output.exists():
            parser.error("Choose a new output directory")
        from model_loader import load_worldmem, scale_memory_attention

        model, device = load_worldmem(args.config, args.weights, seed=42, cpu_threads=1)
        scale_memory_attention(model, 1.25)
        if (model.n_tokens, model.memory_condition_length, model.diffusion_model.ddim_sampling_eta) != (3, 8, 0):
            raise ValueError("Use WorldMem with 3 context frames, 8 memory slots and deterministic DDIM")
    if args.bank:
        with np.load(args.bank, allow_pickle=False) as data:
            bank = [data[k] for k in MEMORY_NAMES]
    else:
        _, bank = encode_video_bank(model, args.manifest, device)
    if args.cameras:
        align_cameras(bank, args.cameras)
    validate_bank(bank)
    audit(bank, poses)
    if args.audit:
        return

    model.encode = None
    args.output.mkdir(parents=True)
    digest = hashlib.sha256()
    for array in [poses, actions, *bank]:
        digest.update(np.ascontiguousarray(array))
    data = (poses, actions, digest.hexdigest(), bank, model, device)
    predict(args.output, data)
    sequence(args.output, data)


if __name__ == "__main__":
    main()
