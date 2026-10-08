import random
import time
from collections import defaultdict
from functools import partial
from typing import Dict, List

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLFlux2

from tasks.gfd_opd.arguments import Flux2GfdOpdArguments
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
from tasks.gfd_opd.flux2_utils import Flux2TextEncoder, flux2_vae_decode, inference_sigmas
from tasks.gfd_opd.prompt_dataset import qwen3_tokenizer_fn
from tasks.gfd_opd.runtime import FrozenModelRuntime, StudentRuntime, frozen_model_args
from veomni.arguments import parse_args
from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.diffusers.flux2klein.modeling_flux2klein import build_flux2klein_seq_params
from veomni.schedulers.sde_step import sde_step_with_logprob
from veomni.trainer.callbacks import TrainerState
from veomni.utils import helper
from veomni.utils.device import synchronize


logger = helper.create_logger(__name__)


def main():
    args = parse_args(Flux2GfdOpdArguments)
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
    channels = student.model_config.in_channels

    text_encoder = Flux2TextEncoder(
        "klein",
        args.model.text_encoder_path,
        args.model.text_tokenizer_path,
        args.model.max_text_token_len,
        args.model.hidden_states_layers,
        device,
        dtype,
    )
    teacher_encoders = [
        Flux2TextEncoder(
            spec.family,
            spec.text_encoder_path,
            spec.tokenizer_path,
            spec.max_text_token_len,
            spec.hidden_states_layers,
            device,
            dtype,
        )
        for spec in args.teachers
    ]
    vae = None
    if opd.log_image_every_n_steps > 0:
        vae = AutoencoderKLFlux2.from_pretrained(args.model.vae_path).to(device, dtype=dtype).eval()
        vae.requires_grad_(False)
    helper.print_device_mem_info("VRAM usage after building all models")

    height, width = args.data.resolution
    latent_hw = (height // 16, width // 16)
    data = RoundRobinData(
        build_prompt_loaders(
            args, latent_hw, tokenize=qwen3_tokenizer_fn(text_encoder.tokenizer, args.model.max_text_token_len)
        )
    )

    student._build_lr_scheduler(args.train.train_steps)
    student.save_model_assets()
    student.load()
    global_step = student.global_step

    dp_rank = get_parallel_state().dp_rank
    window_rng = random.Random(args.train.seed + dp_rank)
    generator = torch.Generator(device=device).manual_seed(args.train.seed + dp_rank)
    txt_len = args.model.max_text_token_len

    neg_student = None
    neg_teachers: Dict[int, torch.Tensor] = {}
    if opd.rollout_cfg or opd.guided:
        neg_student = text_encoder.encode([""])
        neg_teachers = {i: enc.encode([""]) for i, enc in enumerate(teacher_encoders)}

    def packed(embeds: torch.Tensor) -> torch.Tensor:
        return embeds.reshape(-1, embeds.shape[-1])

    def velocity(model, latents, embeds, t_curr, seq_params) -> torch.Tensor:
        return model(
            hidden_states=latents.to(dtype),
            timestep=t_curr,
            guidance=None,
            encoder_hidden_states=embeds,
            packed_seq_params=seq_params,
            return_dict=False,
        )[0].float()

    def ode_sample(model, grid, embeds, neg, seq_params, num_steps, cfg) -> torch.Tensor:
        seqlens = grid.prod(dim=-1)
        sig = inference_sigmas(grid, num_steps)
        sig_tok = sig.repeat_interleave(seqlens, dim=0)
        latents = torch.randn(int(seqlens.sum()), channels, device=device, dtype=dtype, generator=generator)
        for i in range(num_steps):
            v = velocity(model, latents, embeds, sig[:, i], seq_params)
            if cfg > 1.0:
                v = compose_cfg(v, velocity(model, latents, neg, sig[:, i], seq_params), cfg)
            latents, _, _, _ = sde_step_with_logprob(
                v,
                t_curr=sig_tok[:, i : i + 1],
                t_prev=sig_tok[:, i + 1 : i + 2],
                t_max=sig_tok[:, 1:2],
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
        teacher_encoder = teacher_encoders[slot]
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
            seqlens = grid.prod(dim=-1)
            seq_params = build_flux2klein_seq_params(grid_cpu, torch.full((batch_size,), txt_len)).to(device)
            teacher_seq_params = build_flux2klein_seq_params(
                grid_cpu, torch.full((batch_size,), spec.max_text_token_len)
            ).to(device)
            window = pick_sde_window(opd, window_rng)

            student.eval()
            with torch.no_grad():
                embeds = packed(
                    text_encoder.encode_tokens(
                        batch["txt_input_ids"].to(device), batch["txt_attention_mask"].to(device)
                    )
                )
                teacher_embeds = packed(teacher_encoder.encode(prompts))
                neg_embeds = packed(neg_student.expand(batch_size, -1, -1)) if neg_student is not None else None
                teacher_neg = packed(neg_teachers[slot].expand(batch_size, -1, -1)) if slot in neg_teachers else None

                sig = inference_sigmas(grid, opd.sampling_num_steps)
                sig_tok = sig.repeat_interleave(seqlens, dim=0)
                latents = torch.randn(int(seqlens.sum()), channels, device=device, dtype=dtype, generator=generator)
                snapshots = []
                for i in range(opd.sampling_num_steps):
                    if i == window[0]:
                        snapshots.append(latents)
                    v = velocity(student, latents, embeds, sig[:, i], seq_params)
                    if opd.rollout_cfg:
                        v = compose_cfg(
                            v, velocity(student, latents, neg_embeds, sig[:, i], seq_params), opd.cfg_scale
                        )
                    latents, _, _, _ = sde_step_with_logprob(
                        v,
                        t_curr=sig_tok[:, i : i + 1],
                        t_prev=sig_tok[:, i + 1 : i + 2],
                        t_max=sig_tok[:, 1:2],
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

                t_curr = sig[:, i_global]
                x_t, x_next = snapshots[index], snapshots[index + 1]

                def step(v, _t=i_global, _x=x_t, _xn=x_next, _grid=grid, _sig=sig_tok):
                    _, _, mean, std = sde_step_with_logprob(
                        v,
                        t_curr=_sig[:, _t : _t + 1],
                        t_prev=_sig[:, _t + 1 : _t + 2],
                        t_max=_sig[:, 1:2],
                        sample=_x,
                        prev_sample=_xn,
                        sde_noise_level=opd.sde_noise_level,
                        sde_type=opd.sde_type,
                        grid_thw=_grid,
                    )
                    return mean, std

                cond = partial(velocity, latents=x_t, embeds=embeds, t_curr=t_curr, seq_params=seq_params)
                uncond = partial(velocity, latents=x_t, embeds=neg_embeds, t_curr=t_curr, seq_params=seq_params)
                teacher_cond = partial(
                    velocity, latents=x_t, embeds=teacher_embeds, t_curr=t_curr, seq_params=teacher_seq_params
                )
                teacher_uncond = partial(
                    velocity, latents=x_t, embeds=teacher_neg, t_curr=t_curr, seq_params=teacher_seq_params
                )
                v_s_cond = cond(student)
                v_s_uncond = uncond(student) if opd.rollout_cfg else None
                with torch.no_grad():
                    v_t_cond = teacher_cond(teacher)
                    v_t_uncond = teacher_uncond(teacher) if (opd.rollout_cfg or opd.guided) else None
                ref_cond = once(partial(cond, ref)) if ref is not None else None
                ref_uncond = once(partial(uncond, ref)) if ref is not None else None

                loss = opd_step_loss(
                    opd, guided_cfg, step, v_s_cond, v_s_uncond, v_t_cond, v_t_uncond, ref_cond, ref_uncond, info
                )
                loss = loss / num_micro
                loss.backward()
                total_loss += loss.item()

            last_batch = (grid, prompts, embeds, neg_embeds, seq_params, latents)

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
            grid, prompts, embeds, neg_embeds, seq_params, rollout_latents = last_batch
            student.eval()
            with torch.no_grad():
                if opd.log_image_cfg_scale > 1.0 and not (opd.rollout_cfg or opd.guided):
                    if neg_embeds is None:
                        neg_embeds = packed(text_encoder.encode([""]).expand(len(prompts), -1, -1))
                    final = ode_sample(
                        student, grid, embeds, neg_embeds, seq_params, opd.log_image_num_steps, opd.log_image_cfg_scale
                    )
                else:
                    final = rollout_latents
                if rank0:
                    n = min(opd.num_images_to_log, len(prompts))
                    images = []
                    offset = 0
                    for j in range(n):
                        _, h, w = grid[j].tolist()
                        images.append(
                            tensor_to_pil(flux2_vae_decode(vae, final[offset : offset + h * w], h, w, dtype))
                        )
                        offset += h * w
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
