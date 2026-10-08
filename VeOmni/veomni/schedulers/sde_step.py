import math
from typing import Optional, Tuple, Union

import torch


def sde_step_with_logprob(
    model_output: torch.Tensor,
    t_curr: Union[float, torch.Tensor],
    t_prev: Union[float, torch.Tensor],
    t_max: Union[float, torch.Tensor],
    sample: torch.Tensor,
    sde_noise_level: float = 0.7,
    prev_sample: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    sde_type: str = "cps",
    grid_thw: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One reverse flow-matching step as a Gaussian transition.

    ``model_output`` is the predicted velocity on packed image tokens ``[S, C]``; ``t_*`` broadcast
    against it (a scalar ``[1, 1]`` or per-token ``[S, 1]``). Returns
    ``(prev_sample, log_prob, prev_sample_mean, std_dev_t)``. When ``prev_sample`` is given the
    mean and std are evaluated for that fixed transition instead of drawing a new sample, which is
    how the KL between two policies at the same state is computed.

    ``sde_type="sde"`` is the Flow-GRPO SDE; ``"cps"`` is the coefficient-preserving sampler whose
    noise level is set by ``sde_noise_level`` (0 recovers the deterministic Euler step).
    """
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    dt = t_prev - t_curr

    if sde_type == "sde":
        std_dev_t = torch.sqrt(t_curr / (1 - torch.where(t_curr == 1, t_max, t_curr))) * sde_noise_level
        prev_sample_mean = (
            sample * (1 + std_dev_t**2 / (2 * t_curr) * dt)
            + model_output * (1 + std_dev_t**2 * (1 - t_curr) / (2 * t_curr)) * dt
        )
        if prev_sample is None:
            noise = torch.randn(model_output.shape, generator=generator, device=sample.device, dtype=sample.dtype)
            prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-dt) * noise
        log_prob = (
            -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * (std_dev_t * torch.sqrt(-dt)) ** 2)
            - torch.log(std_dev_t * torch.sqrt(-dt))
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )
    elif sde_type == "cps":
        std_dev_t = t_prev * math.sin(sde_noise_level * math.pi / 2)
        pred_x0 = sample - t_curr * model_output
        pred_x1 = sample + model_output * (1 - t_curr)
        prev_sample_mean = pred_x0 * (1 - t_prev) + pred_x1 * torch.sqrt(t_prev**2 - std_dev_t**2)
        if prev_sample is None:
            noise = torch.randn(model_output.shape, generator=generator, device=sample.device, dtype=sample.dtype)
            prev_sample = prev_sample_mean + std_dev_t * noise
        log_prob = -((prev_sample.detach() - prev_sample_mean) ** 2)
    else:
        raise ValueError(f"Unknown sde_type {sde_type!r}, expected 'sde' or 'cps'.")

    if grid_thw is not None:
        log_prob = log_prob.split(grid_thw.prod(dim=-1).tolist(), dim=0)
        log_prob = torch.stack([item.mean() for item in log_prob], dim=0)
    else:
        log_prob = log_prob.mean().unsqueeze(0)

    return prev_sample, log_prob, prev_sample_mean, std_dev_t
