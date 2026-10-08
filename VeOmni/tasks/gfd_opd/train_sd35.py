import random
import time
from collections import defaultdict
from functools import partial
from typing import Dict, List

import torch
import torch.distributed as dist
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler

from tasks.gfd_opd.arguments import SD35GfdOpdArguments
from tasks.gfd_opd.common import (
    RoundRobinData,
    build_prompt_loaders,
    compose_cfg,
    noise_level_at,
    once,
    opd_step_loss,
    pick_sde_window,
    reduce_metrics,
    save_sample_images,
    setup_distributed,
    tensor_to_pil,
)
from tasks.gfd_opd.runtime import FrozenModelRuntime, StudentRuntime, frozen_model_args
from tasks.gfd_opd.sd35_utils import SD35TextEncoder, flow_match_schedule, unpatchify_packed, vae_decode
from veomni.arguments import parse_args
from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.diffusers.sd35.modeling_sd35 import build_sd35_seq_params
from veomni.schedulers.sde_step import sde_step_with_logprob
from veomni.trainer.callbacks import TrainerState
from veomni.utils import helper
from veomni.utils.device import synchronize


logger = helper.create_logger(__name__)


def main():
    args = parse_args(SD35GfdOpdArguments)
    opd = args.opd
    device = setup_distributed(args)
    dtype = torch.bfloat16
    rank0 = args.train.global_rank == 0

    student = StudentRuntime(args.model, "base", train=args.train)
    teachers = [
        FrozenModelRuntime(frozen_model_args(spec.model_path, args.model), f"teacher{i}", train=args.train)
        for i, spec in enumerate(args.teachers)
    ]
    ref = None
    if opd.use_ref:
        ref = FrozenModelRuntime(
            frozen_model_args(args.ref.model_path, args.model, args.ref.config_path), "ref", train=args.train
        )
    config = student.model_config
    patch, channels = config.patch_size, config.in_channels

    text_encoder = SD35TextEncoder(args.model, device, dtype, config.joint_attention_dim)
    vae = None
    if opd.log_image_every_n_steps > 0:
        vae = AutoencoderKL.from_pretrained(args.model.vae_path).to(device, dtype=dtype).eval()
        vae.requires_grad_(False)
    helper.print_device_mem_info("VRAM usage after building all models")

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model.scheduler_path)
    timesteps, sigmas = flow_match_schedule(scheduler, opd.sampling_num_steps, device)
    log_timesteps, log_sigmas = flow_match_schedule(scheduler, opd.log_image_num_steps, device)

    height, width = args.data.resolution
    latent_hw = (height // 8 // patch, width // 8 // patch)
    data = RoundRobinData(build_prompt_loaders(args, latent_hw))

    student._build_lr_scheduler(args.train.train_steps)
    student.save_model_assets()
    student.load()
    global_step = student.global_step

    dp_rank = get_parallel_state().dp_rank
    window_rng = random.Random(args.train.seed + dp_rank)
    generator = torch.Generator(device=device).manual_seed(args.train.seed + dp_rank)

    if rank0 and args.train.wandb.enable:
        import wandb

        wandb.init(project=args.train.wandb.project, name=args.train.wandb.name, id=args.train.wandb.id)

    neg_embeds_cache: Dict[int, tuple] = {}

    def negative(batch_size: int):
        if batch_size not in neg_embeds_cache:
            neg_embeds_cache[batch_size] = text_encoder.encode([""] * batch_size)
        return neg_embeds_cache[batch_size]

    def velocity(model, latents, embeds, pooled, t_model, seq_params, grid_cpu) -> torch.Tensor:
        spatial = unpatchify_packed(latents.to(dtype), grid_cpu, channels, patch)
        return model(
            hidden_states=spatial,
            encoder_hidden_states=embeds,
            pooled_projections=pooled,
            timestep=t_model,
            packed_seq_params=seq_params,
            return_dict=False,
        )[0].float()

    def ode_sample(model, grid_cpu, embeds, pooled, neg, steps_t, steps_sigma, cfg) -> torch.Tensor:
        batch_size = grid_cpu.shape[0]
        seq_params = build_sd35_seq_params(grid_cpu, torch.full((batch_size,), text_encoder.seq_len)).to(device)
        grid = grid_cpu.to(device)
        latents = torch.randn(
            int(grid_cpu.prod(dim=-1).sum()), patch * patch * channels, device=device, dtype=dtype, generator=generator
        )
        for i in range(len(steps_t)):
            t_model = steps_t[i].expand(batch_size).to(dtype)
            v = velocity(model, latents, embeds, pooled, t_model, seq_params, grid_cpu)
            if cfg > 1.0:
                v = compose_cfg(v, velocity(model, latents, *neg, t_model, seq_params, grid_cpu), cfg)
            latents, _, _, _ = sde_step_with_logprob(
                v,
                t_curr=steps_sigma[i].view(1, 1),
                t_prev=steps_sigma[i + 1].view(1, 1),
                t_max=steps_sigma[1].view(1, 1),
                sample=latents,
                sde_noise_level=0.0,
                sde_type=opd.sde_type,
                grid_thw=grid,
            )
            latents = latents.to(dtype)
        return latents

    logger.info_rank0(f"Start training from step {global_step} to {args.train.train_steps}")
    while global_step < args.train.train_steps:
        global_step += 1
        slot = (global_step - 1) % len(data)
        spec = args.teachers[slot]
        teacher = teachers[slot]
        guided_cfg = spec.guided_cfg if spec.guided_cfg is not None else opd.guided_cfg

        micro_batches = data.next(slot)
        num_micro = len(micro_batches)
        synchronize()
        step_start = time.time()
        total_loss = 0.0
        info: Dict[str, List[torch.Tensor]] = defaultdict(list)
        last_batch = None

        for mb_idx, batch in enumerate(micro_batches):
            prompts: List[str] = batch["prompt"]
            batch_size = len(prompts)
            grid_cpu = batch["image_grid_thw"]
            grid = grid_cpu.to(device)
            seq_params = build_sd35_seq_params(grid_cpu, torch.full((batch_size,), text_encoder.seq_len)).to(device)
            window = pick_sde_window(opd, window_rng)

            student.eval()
            with torch.no_grad():
                embeds, pooled = text_encoder.encode(prompts)
                need_neg = opd.rollout_cfg or opd.guided
                neg_embeds, neg_pooled = negative(batch_size) if need_neg else (None, None)

                latents = torch.randn(
                    int(grid_cpu.prod(dim=-1).sum()),
                    patch * patch * channels,
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
                snapshots = []
                for i in range(opd.sampling_num_steps):
                    if i == window[0]:
                        snapshots.append(latents)
                    t_model = timesteps[i].expand(batch_size).to(dtype)
                    v = velocity(student, latents, embeds, pooled, t_model, seq_params, grid_cpu)
                    if opd.rollout_cfg:
                        v_u = velocity(student, latents, neg_embeds, neg_pooled, t_model, seq_params, grid_cpu)
                        v = compose_cfg(v, v_u, opd.cfg_scale)
                    latents, _, _, _ = sde_step_with_logprob(
                        v,
                        t_curr=sigmas[i].view(1, 1),
                        t_prev=sigmas[i + 1].view(1, 1),
                        t_max=sigmas[1].view(1, 1),
                        sample=latents,
                        sde_noise_level=noise_level_at(i, window, opd.sde_noise_level),
                        generator=generator,
                        sde_type=opd.sde_type,
                        grid_thw=grid,
                    )
                    latents = latents.to(dtype)
                    if window[0] <= i < window[1]:
                        snapshots.append(latents)

            student.train()
            for index in range(opd.sde_window_size):
                i_global = window[0] + index
                last = mb_idx == num_micro - 1 and index == opd.sde_window_size - 1
                student.model.set_requires_gradient_sync(last)

                t_model = timesteps[i_global].expand(batch_size).to(dtype)
                x_t, x_next = snapshots[index], snapshots[index + 1]

                def step(v, _t=i_global, _x=x_t, _xn=x_next, _grid=grid):
                    _, _, mean, std = sde_step_with_logprob(
                        v,
                        t_curr=sigmas[_t].view(1, 1),
                        t_prev=sigmas[_t + 1].view(1, 1),
                        t_max=sigmas[1].view(1, 1),
                        sample=_x,
                        prev_sample=_xn,
                        sde_noise_level=opd.sde_noise_level,
                        sde_type=opd.sde_type,
                        grid_thw=_grid,
                    )
                    return mean, std

                cond = partial(
                    velocity,
                    latents=x_t,
                    embeds=embeds,
                    pooled=pooled,
                    t_model=t_model,
                    seq_params=seq_params,
                    grid_cpu=grid_cpu,
                )
                uncond = partial(
                    velocity,
                    latents=x_t,
                    embeds=neg_embeds,
                    pooled=neg_pooled,
                    t_model=t_model,
                    seq_params=seq_params,
                    grid_cpu=grid_cpu,
                )
                v_s_cond = cond(student)
                v_s_uncond = uncond(student) if opd.rollout_cfg else None
                with torch.no_grad():
                    v_t_cond = cond(teacher)
                    v_t_uncond = uncond(teacher) if (opd.rollout_cfg or opd.guided) else None
                ref_cond = once(partial(cond, ref)) if ref is not None else None
                ref_uncond = once(partial(uncond, ref)) if ref is not None else None

                loss = opd_step_loss(
                    opd, guided_cfg, step, v_s_cond, v_s_uncond, v_t_cond, v_t_uncond, ref_cond, ref_uncond, info
                )
                loss = loss / num_micro
                loss.backward()
                total_loss += loss.item()

            last_batch = (grid_cpu, prompts, latents)

        grad_norm = student.clip_grad_norm()
        grad_norm = grad_norm.item() if hasattr(grad_norm, "item") else float(grad_norm)
        student.optimizer.step()
        student.lr_scheduler.step()
        student.optimizer.zero_grad()
        student.global_step = global_step

        metrics = reduce_metrics(info)
        metrics["loss"] = reduce_metrics({"loss": [torch.tensor(total_loss, device=device)]})["loss"]
        synchronize()
        step_time = time.time() - step_start
        lr = max(student.lr_scheduler.get_last_lr())
        logger.info_rank0(
            f"step {global_step} [{spec.name}] loss {metrics['loss']:.6f} grad_norm {grad_norm:.4f} "
            f"lr {lr:.2e} time {step_time:.2f}s"
        )
        if rank0 and args.train.wandb.enable:
            import wandb

            wandb.log(
                {
                    **{f"train/{k}": v for k, v in metrics.items()},
                    "train/grad_norm": grad_norm,
                    "train/lr": lr,
                    "train/step_time": step_time,
                    "train/teacher_slot": slot,
                },
                step=global_step,
            )

        if opd.log_image_every_n_steps > 0 and global_step % opd.log_image_every_n_steps == 0:
            grid_cpu, prompts, rollout_latents = last_batch
            student.eval()
            with torch.no_grad():
                if opd.log_image_cfg_scale > 1.0 and not (opd.rollout_cfg or opd.guided):
                    embeds, pooled = text_encoder.encode(prompts)
                    final = ode_sample(
                        student,
                        grid_cpu,
                        embeds,
                        pooled,
                        negative(len(prompts)),
                        log_timesteps,
                        log_sigmas,
                        opd.log_image_cfg_scale,
                    )
                else:
                    final = rollout_latents
                if rank0:
                    n = min(opd.num_images_to_log, len(prompts))
                    spatial = unpatchify_packed(final.to(dtype), grid_cpu, channels, patch)[:n]
                    images = [tensor_to_pil(vae_decode(vae, x)) for x in spatial]
                    save_sample_images(
                        images, prompts[:n], args.train.checkpoint.output_dir, global_step, args.train.wandb.enable
                    )
            student.train()

        if args.train.checkpoint.save_steps and global_step % args.train.checkpoint.save_steps == 0:
            student.save_dcp(TrainerState(global_step=global_step))

    state = TrainerState(global_step=global_step)
    if args.train.checkpoint.save_hf_weights:
        student.save_hf_or_lora(state, stage="train_end")
    helper.print_device_mem_info("VRAM usage")
    dist.barrier()


if __name__ == "__main__":
    main()
