"""Initialize WorldMem and scale the retrieved-view attention updates."""
import random

import numpy as np
import torch
from omegaconf import OmegaConf
from algorithms.worldmem import WorldMemMinecraft


def load_worldmem(config_path, weights, seed=42, *, cpu_threads=3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(cpu_threads)
    torch.set_float32_matmul_precision("high")
    cfg = OmegaConf.load(config_path)
    print("Building WorldMem", flush=True)
    model = WorldMemMinecraft(cfg)
    for module, path in [(model.diffusion_model, weights / 'diffusion_only.ckpt'),
                         (model.vae, weights / 'vae_only.ckpt'),
                         (model.pose_prediction_model, weights / 'pose_prediction_model_only.ckpt')]:
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        module.load_state_dict(state['state_dict'], strict=True)
        del state
        print(f"Loaded {path}", flush=True)
    device = torch.device('cuda')
    model.to(device).eval()
    # Keep the pose calculations and memory state in float32.
    denoise = model.diffusion_model.model.forward
    def amp_denoise(*args, **kwargs):
        with torch.autocast("cuda", dtype=torch.float16):
            return denoise(*args, **kwargs).float()
    model.diffusion_model.model.forward = amp_denoise
    return model, device


def scale_memory_attention(model, scale):
    """Scale each retrieved-view attention update before the block's learned gate."""
    branches = [block.r_attn for block in model.diffusion_model.model.blocks if block.use_memory_attention]
    if not branches:
        raise ValueError("This denoiser has no memory attention blocks")
    if scale != 1:
        def scale_output(module, inputs, output):
            return output * scale

        for branch in branches:
            branch.register_forward_hook(scale_output)
    return len(branches)
