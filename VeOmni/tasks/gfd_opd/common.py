import json
import os
import random
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from PIL import Image

from veomni.arguments import save_args
from veomni.data import build_dataloader
from veomni.distributed.parallel_state import get_parallel_state, init_parallel_state_from_config
from veomni.utils import helper
from veomni.utils.device import get_device_type, get_dist_comm_backend, get_torch_device
from veomni.utils.dist_utils import all_reduce

from .arguments import GfdOpdArguments, OpdArguments
from .prompt_dataset import PromptCollator, PromptDataset, read_prompts


logger = helper.create_logger(__name__)

# velocity -> (prev_sample_mean, std) for one fixed SDE transition
StepFn = Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def setup_distributed(args: GfdOpdArguments) -> torch.device:
    device = torch.device(f"{get_device_type()}:{args.train.local_rank}")
    get_torch_device().set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend=get_dist_comm_backend())
    init_parallel_state_from_config(args.model.accelerator, name="base")
    helper.set_seed(args.train.seed, args.train.enable_full_determinism)
    if args.train.local_rank == 0:
        helper.enable_third_party_logging()
    if args.train.global_rank == 0:
        logger.info(json.dumps(asdict(args), indent=2, default=str))
        save_args(args, args.train.checkpoint.output_dir)
    return device


def build_prompt_loaders(
    args: GfdOpdArguments,
    latent_hw: Tuple[int, int],
    tokenize: Optional[Callable[[str], Dict[str, torch.Tensor]]] = None,
):
    loaders = []
    for spec in args.teachers:
        samples = read_prompts(spec.prompt_path)
        logger.info_rank0(f"[{spec.name}] {len(samples)} prompts from {spec.prompt_path}")
        dataset = PromptDataset(samples, latent_hw, tokenize=tokenize, shuffle_seed=args.train.seed)
        loaders.append(
            build_dataloader(
                dataloader_type=args.data.dataloader.type,
                dataset=dataset,
                micro_batch_size=args.train.micro_batch_size,
                global_batch_size=args.train.global_batch_size,
                dataloader_batch_size=args.train.dataloader_batch_size,
                max_seq_len=0,
                train_steps=args.train.train_steps,
                dyn_bsz=False,
                num_workers=args.data.dataloader.num_workers,
                drop_last=args.data.dataloader.drop_last,
                pin_memory=args.data.dataloader.pin_memory,
                prefetch_factor=args.data.dataloader.prefetch_factor,
                persistent_workers=args.data.dataloader.persistent_workers,
                in_order=args.data.dataloader.in_order,
                seed=args.train.seed,
                shuffle=True,
                collate_fn=PromptCollator(),
                save_steps=args.train.checkpoint.save_steps,
            )
        )
    return loaders


class RoundRobinData:
    """One dataloader per teacher; step ``s`` draws from slot ``(s - 1) % n`` and restarts exhausted loaders."""

    def __init__(self, loaders):
        self.loaders = loaders
        self.iters = [iter(loader) for loader in loaders]
        self.epochs = [0] * len(loaders)

    def __len__(self):
        return len(self.loaders)

    def next(self, slot: int) -> List[Dict[str, Any]]:
        try:
            return next(self.iters[slot])
        except StopIteration:
            self.epochs[slot] += 1
            self.loaders[slot].set_epoch(self.epochs[slot])
            self.iters[slot] = iter(self.loaders[slot])
            return next(self.iters[slot])


def pick_sde_window(opd: OpdArguments, rng: random.Random) -> Tuple[int, int]:
    end_max = min(opd.sde_window_range[1], opd.sampling_num_steps - 1)
    start = rng.randint(opd.sde_window_range[0], end_max - opd.sde_window_size)
    return start, start + opd.sde_window_size


def noise_level_at(i: int, window: Tuple[int, int], level: float) -> float:
    return level if window[0] <= i < window[1] else 0.0


def compose_cfg(v_cond: torch.Tensor, v_uncond: torch.Tensor, scale: float) -> torch.Tensor:
    return v_uncond + scale * (v_cond - v_uncond)


def once(fn: Callable[[], torch.Tensor]) -> Callable[[], torch.Tensor]:
    cache: List[torch.Tensor] = []

    def wrapped() -> torch.Tensor:
        if not cache:
            cache.append(fn())
        return cache[0]

    return wrapped


def kl_weight(opd: OpdArguments, std: torch.Tensor) -> torch.Tensor:
    if opd.kl_noise0_uniform_weight and opd.sde_noise_level == 0:
        return torch.full_like(std, 0.5)
    return 1.0 / (2.0 * std.clamp(min=0.05) ** 2)


def _mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b) ** 2).mean()


def opd_step_loss(
    opd: OpdArguments,
    guided_cfg: float,
    step: StepFn,
    v_s_cond: torch.Tensor,
    v_s_uncond: Optional[torch.Tensor],
    v_t_cond: torch.Tensor,
    v_t_uncond: Optional[torch.Tensor],
    ref_cond: Optional[Callable[[], torch.Tensor]],
    ref_uncond: Optional[Callable[[], torch.Tensor]],
    info: Dict[str, List[torch.Tensor]],
) -> torch.Tensor:
    """Loss for one SDE transition from student / teacher / reference velocities at the same state.

    ``ref_cond`` / ``ref_uncond`` are lazy so a reference branch is only run when the target needs it.
    """
    lam = opd.lambda_val

    if opd.pdm_enable:
        e_pos = _mse(v_s_cond, v_t_cond)
        e_dir = _mse(v_s_cond - v_s_uncond, v_t_cond - v_t_uncond)
        info["pdm_pos"].append(e_pos.detach())
        info["pdm_dir"].append(e_dir.detach())
        return opd.kl_weight * (e_pos + opd.pdm_lambda * e_dir)

    if opd.guided:
        v_t = compose_cfg(v_t_cond, v_t_uncond, guided_cfg)
        v_s = v_s_cond
    elif opd.train_cfg_composed:
        v_t = compose_cfg(v_t_cond, v_t_uncond, opd.cfg_scale)
        v_s = compose_cfg(v_s_cond, v_s_uncond, opd.cfg_scale)
    else:
        v_t = v_t_cond
        v_s = v_s_cond

    if opd.loss_type == "velocity_mse":
        loss = _mse(v_s, v_t)
        info["velocity_mse"].append(loss.detach())
        if opd.split_uncond_kl:
            loss = loss + opd.uncond_kl_weight * _mse(v_s_uncond, v_t_uncond)
        return opd.kl_weight * loss

    mean_s, std = step(v_s)
    with torch.no_grad():
        mean_t, _ = step(v_t)
        if opd.use_ref:
            if opd.guided:
                v_r = compose_cfg(ref_cond(), ref_uncond(), guided_cfg)
            elif opd.train_cfg_composed:
                v_r = compose_cfg(ref_cond(), ref_uncond(), opd.cfg_scale)
            else:
                v_r = ref_cond()
            mean_r, _ = step(v_r)
            target = (1.0 - lam) * mean_r + lam * mean_t
            info["teacher_ref_dist"].append(_mse(mean_t, mean_r))
        else:
            target = mean_t

    kl = (kl_weight(opd, std) * ((mean_s - target) ** 2).mean(dim=-1, keepdim=True)).mean()
    info["kl_loss"].append(kl.detach())
    loss = kl

    if opd.split_uncond_kl:
        mean_su, std_u = step(v_s_uncond)
        with torch.no_grad():
            target_u, _ = step(v_t_uncond)
            if opd.use_ref:
                mean_ru, _ = step(ref_uncond())
                target_u = (1.0 - lam) * mean_ru + lam * target_u
        kl_u = (kl_weight(opd, std_u) * ((mean_su - target_u) ** 2).mean(dim=-1, keepdim=True)).mean()
        info["kl_loss_uncond"].append(kl_u.detach())
        loss = loss + opd.uncond_kl_weight * kl_u

    return opd.kl_weight * loss


def reduce_metrics(info: Dict[str, List[torch.Tensor]]) -> Dict[str, float]:
    group = get_parallel_state().fsdp_group
    return {k: all_reduce(torch.stack(v).mean(), group=group) for k, v in info.items()}


def save_sample_images(images: List[Image.Image], prompts: List[str], output_dir: str, step: int, use_wandb: bool):
    save_dir = os.path.join(output_dir, "sampled_images", f"step_{step}")
    os.makedirs(save_dir, exist_ok=True)
    for i, (img, prompt) in enumerate(zip(images, prompts)):
        img.save(os.path.join(save_dir, f"sample_{i}.png"))
        with open(os.path.join(save_dir, f"sample_{i}.txt"), "w") as f:
            f.write(prompt)
    if use_wandb:
        import wandb

        wandb.log(
            {"samples/images": [wandb.Image(img, caption=p[:200]) for img, p in zip(images, prompts)]}, step=step
        )
    logger.info_rank0(f"Saved {len(images)} sample images to {save_dir}")


def tensor_to_pil(decoded: torch.Tensor) -> Image.Image:
    array = ((decoded[0].float() * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype("uint8")
    return Image.fromarray(array)
