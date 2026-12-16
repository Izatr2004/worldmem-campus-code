"""Retrieve a pose-aligned observation and condition WorldMem's final DDIM updates on it."""
from contextlib import contextmanager
import torch


LEVELS = 6


def invert(diffusion, x, target, clean, actions, poses, schedule, kwargs):
    """Deterministic DDIM inversion from the known clean latent to six noisier states."""
    # WorldMem stabilizes the other three context frames and eight memory slots at a fixed time.
    times = torch.full(x.shape[:2], diffusion.stabilization_level - 1, dtype=torch.long, device=x.device)
    context = diffusion.q_sample(x, times, noise=torch.zeros_like(x))
    states = [clean]
    for low in range(LEVELS):
        times[target] = schedule[low].clamp_min(0)
        context[target] = states[-1]
        pred = diffusion.model_predictions(context, times, action_cond=actions, pose_cond=poses, **kwargs)
        # At the clean boundary t = -1 the data x0 is known. Query the network at t = 0 for epsilon.
        x0 = clean if low == 0 else pred.pred_x_start[target]
        alpha_next = diffusion.alphas_cumprod[schedule[low+1]]
        states.append(alpha_next.sqrt()*x0 + (1-alpha_next).sqrt()*pred.pred_noise[target])
    return states


@contextmanager
def condition(diffusion, method, clean, mask, weight, receipt, check_round_trip=False):
    if not 0 < weight <= 1 or diffusion.ddim_sampling_eta != 0 or diffusion.sampling_timesteps != 20:
        raise ValueError("This experiment uses a positive pose gate and WorldMem's 20-step deterministic DDIM sampler")
    original = diffusion.sample_step
    schedule = torch.linspace(-1, diffusion.timesteps-1, diffusion.sampling_timesteps+1, device=clean.device).long()
    initial_noise = None
    path = None
    corrected = []
    changes = []
    blend = mask * weight

    def sample(x, actions, poses, levels, next_levels, **kwargs):
        nonlocal path, initial_noise
        target = len(x)-kwargs["reference_length"]-1
        level = int(levels[target,0])
        if level == diffusion.sampling_timesteps:
            initial_noise = x[target].clone()
        if level <= LEVELS:
            if path is None:
                assert level == LEVELS and initial_noise is not None
                assert torch.count_nonzero(levels).item() == 1 and x.shape[1] == 1
                # Auxiliary model calls leave the ordinary rollout random streams untouched.
                with torch.random.fork_rng(devices=[x.device]):
                    if method == "inverted":
                        path = invert(diffusion, x, target, clean, actions, poses, schedule, kwargs)
                    elif method == "noised":
                        path = [clean]
                        for k in range(1, LEVELS+1):
                            path.append(diffusion.q_sample(clean[None], schedule[k].reshape(1,1),
                                                         noise=initial_noise[None])[0])
                    else:
                        raise ValueError(method)
                    if check_round_trip:
                        probe = x.clone()
                        probe[target] = path[-1]
                        for k in range(LEVELS, 0, -1):
                            a = torch.zeros_like(levels); a[target] = k
                            b = torch.zeros_like(levels); b[target] = k-1
                            probe = original(probe, actions, poses, a, b, **kwargs)
                        error = (probe[target] - clean).abs()
                        receipt["independent_round_trip_masked_latent_mae"] = float(
                            (error*mask).sum()/(mask.expand_as(error).sum()))
            x = x.clone()
            changes.append(((path[level] - x[target])*blend).abs().mean())
            x[target] = torch.lerp(x[target], path[level], blend)
            corrected.append(level)
        return original(x, actions, poses, levels, next_levels, **kwargs)
    diffusion.sample_step = sample
    try:
        yield
    finally:
        diffusion.sample_step = original
    if corrected != list(range(LEVELS, 0, -1)):
        raise RuntimeError(f"Missing targeted denoising steps: {corrected}")
    value = float(torch.stack(changes).mean())
    if not torch.isfinite(torch.tensor(value)) or value <= 0:
        raise ValueError("Invalid guided update")
    receipt.update(levels=corrected, mean_absolute_latent_update=value,
                   inversion_network_calls=LEVELS if method == "inverted" else 0)
