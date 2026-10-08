import torch
import torch.distributed as dist
from diffusers import AutoencoderKLFlux2

from tasks.gfd_opd.arguments import Flux2InferArguments
from tasks.gfd_opd.common import compose_cfg, tensor_to_pil
from tasks.gfd_opd.flux2_utils import Flux2TextEncoder, flux2_vae_decode, inference_sigmas
from tasks.gfd_opd.infer_common import plan_prompts, runtime_train_args, sample_dir, save_images, setup_inference
from tasks.gfd_opd.runtime import InferenceRuntime
from veomni.arguments import parse_args
from veomni.models.diffusers.flux2klein.modeling_flux2klein import build_flux2klein_seq_params
from veomni.schedulers.sde_step import sde_step_with_logprob
from veomni.utils import helper


logger = helper.create_logger(__name__)


@torch.no_grad()
def main():
    args = parse_args(Flux2InferArguments)
    infer = args.infer
    device = setup_inference(args.model, infer)
    dtype = torch.bfloat16
    distilled = args.model.family == "flux2" and infer.guidance_mode == "distilled"
    use_cfg = not distilled and infer.guidance_scale != 1.0

    model = InferenceRuntime(args.model, "base", train=runtime_train_args(infer))
    model.load()
    channels = model.model_config.in_channels

    text_encoder = Flux2TextEncoder(
        args.model.family,
        args.model.text_encoder_path,
        args.model.text_tokenizer_path,
        args.model.max_text_token_len,
        args.model.hidden_states_layers,
        device,
        dtype,
    )
    vae = AutoencoderKLFlux2.from_pretrained(args.model.vae_path).to(device, dtype=dtype).eval()
    helper.empty_cache()

    batch_size = infer.batch_size
    height, width = infer.resolution
    h, w = height // 16, width // 16
    grid = torch.tensor([[1, h, w]] * batch_size, dtype=torch.long, device=device)
    seq_params = build_flux2klein_seq_params(grid.cpu(), torch.full((batch_size,), args.model.max_text_token_len)).to(
        device
    )
    sig = inference_sigmas(grid, infer.num_steps)
    sig_tok = sig.repeat_interleave(grid.prod(dim=-1), dim=0)
    guidance = torch.full((batch_size,), float(infer.guidance_scale), device=device) if distilled else None

    def packed(embeds: torch.Tensor) -> torch.Tensor:
        return embeds.reshape(-1, embeds.shape[-1])

    neg_embeds = packed(text_encoder.encode([""]).expand(batch_size, -1, -1)) if use_cfg else None

    for index, prompt, write in plan_prompts(infer, device):
        if prompt is None:
            continue
        if write:
            logger.info(f"[{index}] {prompt[:80]}")
        embeds = packed(text_encoder.encode([prompt]).expand(batch_size, -1, -1))
        generator = torch.Generator(device=device).manual_seed(infer.seed + max(index, 0))
        latents = torch.randn(batch_size * h * w, channels, device=device, dtype=dtype, generator=generator)
        for i in range(infer.num_steps):
            v = model(
                hidden_states=latents,
                timestep=sig[:, i],
                guidance=guidance,
                encoder_hidden_states=embeds,
                packed_seq_params=seq_params,
                return_dict=False,
            )[0].float()
            if use_cfg:
                v_u = model(
                    hidden_states=latents,
                    timestep=sig[:, i],
                    guidance=None,
                    encoder_hidden_states=neg_embeds,
                    packed_seq_params=seq_params,
                    return_dict=False,
                )[0].float()
                v = compose_cfg(v, v_u, infer.guidance_scale)
            latents, _, _, _ = sde_step_with_logprob(
                v,
                t_curr=sig_tok[:, i : i + 1],
                t_prev=sig_tok[:, i + 1 : i + 2],
                t_max=sig_tok[:, 1:2],
                sample=latents,
                sde_noise_level=0.0,
                sde_type="cps",
                grid_thw=grid,
            )
            latents = latents.to(dtype)

        if write:
            images = [
                tensor_to_pil(flux2_vae_decode(vae, latents[j * h * w : (j + 1) * h * w], h, w, dtype))
                for j in range(batch_size)
            ]
            out_dir = sample_dir(infer.output_dir, index, prompt)
            save_images(images, out_dir)
            logger.info(f"[{index}] saved {len(images)} images to {out_dir}")

    dist.barrier()


if __name__ == "__main__":
    main()
