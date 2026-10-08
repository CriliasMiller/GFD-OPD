from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPTextModelWithProjection, T5EncoderModel, T5TokenizerFast

from .arguments import SD35ModelArguments


class SD35TextEncoder:
    """CLIP-L + CLIP-G + T5-XXL encoding, matching diffusers ``StableDiffusion3Pipeline.encode_prompt``."""

    def __init__(self, args: SD35ModelArguments, device: torch.device, dtype: torch.dtype, joint_attention_dim: int):
        self.device = device
        self.dtype = dtype
        self.args = args
        self.joint_attention_dim = joint_attention_dim
        self.clip = CLIPTextModelWithProjection.from_pretrained(args.text_encoder_path, dtype=dtype).to(device).eval()
        self.clip_2 = (
            CLIPTextModelWithProjection.from_pretrained(args.text_encoder_2_path, dtype=dtype).to(device).eval()
        )
        self.t5 = T5EncoderModel.from_pretrained(args.text_encoder_3_path, dtype=dtype).to(device).eval()
        for m in (self.clip, self.clip_2, self.t5):
            m.requires_grad_(False)
        self.clip_tokenizer = AutoTokenizer.from_pretrained(args.clip_tokenizer_path)
        self.clip_tokenizer_2 = AutoTokenizer.from_pretrained(args.clip_tokenizer_2_path)
        self.t5_tokenizer = T5TokenizerFast.from_pretrained(args.t5_tokenizer_path)

    @property
    def seq_len(self) -> int:
        return self.args.clip_max_length + self.args.t5_max_sequence_length

    def _clip(self, encoder, tokenizer, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = tokenizer(
            prompts, padding="max_length", max_length=self.args.clip_max_length, truncation=True, return_tensors="pt"
        ).input_ids.to(self.device)
        out = encoder(ids, output_hidden_states=True)
        layer = -2 if self.args.clip_skip is None else -(self.args.clip_skip + 2)
        return out.hidden_states[layer], out[0]

    @torch.no_grad()
    def encode(self, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns packed ``(B * seq_len, joint_attention_dim)`` embeddings and ``(B, 2048)`` pooled embeddings."""
        seq_l, pool_l = self._clip(self.clip, self.clip_tokenizer, prompts)
        seq_g, pool_g = self._clip(self.clip_2, self.clip_tokenizer_2, prompts)
        clip_seq = torch.cat([seq_l, seq_g], dim=-1)
        t5_ids = self.t5_tokenizer(
            prompts,
            padding="max_length",
            max_length=self.args.t5_max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        t5_seq = self.t5(t5_ids)[0]
        clip_seq = F.pad(clip_seq, (0, t5_seq.shape[-1] - clip_seq.shape[-1]))
        embeds = torch.cat([clip_seq, t5_seq], dim=-2).to(self.dtype)
        pooled = torch.cat([pool_l, pool_g], dim=-1).to(self.dtype)
        return embeds.reshape(-1, embeds.shape[-1]), pooled


def unpatchify_packed(
    packed: torch.Tensor, image_grid_thw: torch.Tensor, channels: int, patch: int
) -> List[torch.Tensor]:
    """Packed ``(S_img, patch^2 * C)`` tokens -> per-sample ``(1, C, h_p * patch, w_p * patch)`` latents."""
    chunks = packed.split(image_grid_thw.prod(dim=-1).tolist(), dim=0)
    out = []
    for chunk, (_, h_p, w_p) in zip(chunks, image_grid_thw.tolist()):
        x = chunk.reshape(1, h_p, w_p, patch, patch, channels)
        x = torch.einsum("nhwpqc->nchpwq", x)
        out.append(x.reshape(1, channels, h_p * patch, w_p * patch))
    return out


def vae_decode(vae, latents: torch.Tensor) -> torch.Tensor:
    latents = latents / vae.config.scaling_factor + vae.config.shift_factor
    return vae.decode(latents, return_dict=False)[0]


def flow_match_schedule(scheduler, num_steps: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(timesteps [N] in model units, sigmas [N+1] in [0, 1])`` from a diffusers FlowMatchEulerDiscreteScheduler."""
    scheduler.set_timesteps(num_steps, device=device)
    return scheduler.timesteps.clone(), scheduler.sigmas.to(device).float().clone()
