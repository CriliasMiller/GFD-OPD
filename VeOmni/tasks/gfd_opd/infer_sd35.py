import torch
import torch.distributed as dist
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler

from tasks.gfd_opd.arguments import SD35InferArguments
from tasks.gfd_opd.common import compose_cfg, tensor_to_pil
from tasks.gfd_opd.infer_common import plan_prompts, runtime_train_args, sample_dir, save_images, setup_inference
from tasks.gfd_opd.runtime import InferenceRuntime
from tasks.gfd_opd.sd35_utils import SD35TextEncoder, flow_match_schedule, unpatchify_packed, vae_decode
from veomni.arguments import parse_args
from veomni.models.diffusers.sd35.modeling_sd35 import build_sd35_seq_params
from veomni.schedulers.sde_step import sde_step_with_logprob
from veomni.utils import helper


logger = helper.create_logger(__name__)


@torch.no_grad()
def main():
    args = parse_args(SD35InferArguments)
    infer = args.infer
    device = setup_inference(args.model, infer)
    dtype = torch.bfloat16

    model = InferenceRuntime(args.model, "base", train=runtime_train_args(infer))
    model.load()
    config = model.model_config
    patch, channels = config.patch_size, config.in_channels

    text_encoder = SD35TextEncoder(args.model, device, dtype, config.joint_attention_dim)
    vae = AutoencoderKL.from_pretrained(args.model.vae_path).to(device, dtype=dtype).eval()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model.scheduler_path)
    timesteps, sigmas = flow_match_schedule(scheduler, infer.num_steps, device)
    helper.empty_cache()

    batch_size = infer.batch_size
    height, width = infer.resolution
    grid_cpu = torch.tensor([[1, height // 8 // patch, width // 8 // patch]] * batch_size, dtype=torch.long)
    grid = grid_cpu.to(device)
    seq_params = build_sd35_seq_params(grid_cpu, torch.full((batch_size,), text_encoder.seq_len)).to(device)
    neg_embeds, neg_pooled = text_encoder.encode([""] * batch_size)

    for index, prompt, write in plan_prompts(infer, device):
        if prompt is None:
            continue
        if write:
            logger.info(f"[{index}] {prompt[:80]}")
        embeds, pooled = text_encoder.encode([prompt] * batch_size)
        generator = torch.Generator(device=device).manual_seed(infer.seed + max(index, 0))
        latents = torch.randn(
            int(grid_cpu.prod(dim=-1).sum()), patch * patch * channels, device=device, dtype=dtype, generator=generator
        )
        for i in range(infer.num_steps):
            t_model = timesteps[i].expand(batch_size).to(dtype)
            spatial = unpatchify_packed(latents, grid_cpu, channels, patch)
            v = model(
                hidden_states=spatial,
                encoder_hidden_states=embeds,
                pooled_projections=pooled,
                timestep=t_model,
                packed_seq_params=seq_params,
                return_dict=False,
            )[0].float()
            if infer.guidance_scale > 1.0:
                v_u = model(
                    hidden_states=spatial,
                    encoder_hidden_states=neg_embeds,
                    pooled_projections=neg_pooled,
                    timestep=t_model,
                    packed_seq_params=seq_params,
                    return_dict=False,
                )[0].float()
                v = compose_cfg(v, v_u, infer.guidance_scale)
            latents, _, _, _ = sde_step_with_logprob(
                v,
                t_curr=sigmas[i].view(1, 1),
                t_prev=sigmas[i + 1].view(1, 1),
                t_max=sigmas[1].view(1, 1),
                sample=latents,
                sde_noise_level=0.0,
                sde_type="cps",
                grid_thw=grid,
            )
            latents = latents.to(dtype)

        if write:
            images = [tensor_to_pil(vae_decode(vae, x)) for x in unpatchify_packed(latents, grid_cpu, channels, patch)]
            out_dir = sample_dir(infer.output_dir, index, prompt)
            save_images(images, out_dir)
            logger.info(f"[{index}] saved {len(images)} images to {out_dir}")

    dist.barrier()


if __name__ == "__main__":
    main()
