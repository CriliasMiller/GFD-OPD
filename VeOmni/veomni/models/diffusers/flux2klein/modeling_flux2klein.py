"""
Flux2Klein model for VeOmni — packed sequence (varlen) implementation.

All weight names match the diffusers checkpoint exactly.

Packed mode: hidden_states [S_img, D], encoder_hidden_states [S_txt, D]
Uses flash_attn_varlen_func for variable-length attention.
Mirrors the diffusers ``Flux2Transformer2DModel`` (FLUX.2-dev and FLUX.2 Klein share this architecture).
"""

import math
from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from flash_attn import flash_attn_varlen_func
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_flux2klein import Flux2KleinConfig


# ---------------------------------------------------------------------------
# PackedSeqParams — manages cu_seqlens, modality_ids, sample_ids, pos_ids
# ---------------------------------------------------------------------------


@dataclass
class PackedSeqParams:
    """Packed sequence parameters for Flux2Klein varlen attention."""

    modality_ids: torch.Tensor  # [S_total] — 0=text, 1=image
    sample_ids: torch.Tensor  # [S_total] — maps each token to sample index [0..B-1]
    adaln_select_ids_img: torch.Tensor  # [S_img] — maps each img token to sample index
    adaln_select_ids_txt: torch.Tensor  # [S_txt] — maps each txt token to sample index
    pos_ids: torch.Tensor  # [S_total, 4] — 4D position IDs for RoPE (T, H, W, L)
    cu_seqlens_q: torch.Tensor  # [B+1] — cumulative seq lengths per sample (txt+img)
    cu_seqlens_kv: torch.Tensor  # [B+1]
    max_seqlen_q: int
    max_seqlen_kv: int

    def to(self, *args, **kwargs):
        self.modality_ids = self.modality_ids.to(*args, **kwargs)
        self.sample_ids = self.sample_ids.to(*args, **kwargs)
        self.adaln_select_ids_img = self.adaln_select_ids_img.to(*args, **kwargs)
        self.adaln_select_ids_txt = self.adaln_select_ids_txt.to(*args, **kwargs)
        self.pos_ids = self.pos_ids.to(*args, **kwargs)
        self.cu_seqlens_q = self.cu_seqlens_q.to(*args, **kwargs)
        self.cu_seqlens_kv = self.cu_seqlens_kv.to(*args, **kwargs)
        return self


def build_flux2klein_seq_params(
    image_grid_thw: torch.Tensor,
    txt_seqlens: torch.Tensor,
) -> PackedSeqParams:
    """
    Build PackedSeqParams for Flux2Klein.

    Args:
        image_grid_thw: (B, 3) — [[1, h1, w1], [1, h2, w2], ...]  (patchified latent grid)
        txt_seqlens: (B,) — text sequence lengths per sample

    Returns:
        PackedSeqParams with interleaved text+image per sample:
            [txt_0, img_0, txt_1, img_1, ...]
    """
    B = image_grid_thw.shape[0]
    img_seqlens = image_grid_thw.prod(dim=-1)  # [B]
    sample_seqlens = txt_seqlens + img_seqlens  # [B]
    total_length = sample_seqlens.sum().item()

    modality_ids = torch.zeros(total_length, dtype=torch.long)
    pos_ids = torch.zeros((total_length, 4), dtype=torch.float32)  # 4D: T, H, W, L
    sample_ids = torch.zeros(total_length, dtype=torch.long)

    adaln_img_list = []
    adaln_txt_list = []

    start = 0
    for i in range(B):
        tl = txt_seqlens[i].item()
        il = img_seqlens[i].item()
        _, h, w = image_grid_thw[i]

        # Text tokens: modality=0
        modality_ids[start : start + tl] = 0
        # Text position IDs: (T=0, H=0, W=0, L=0..tl-1)
        pos_ids[start : start + tl, 3] = torch.arange(tl, dtype=torch.float32)

        # Image tokens: modality=1
        modality_ids[start + tl : start + tl + il] = 1
        # Image position IDs: (T=0, H=0..h-1, W=0..w-1, L=0)
        pos_ids[start + tl : start + tl + il, 1] = (
            torch.arange(h, dtype=torch.float32).view(-1, 1).expand(-1, w).reshape(-1)
        )
        pos_ids[start + tl : start + tl + il, 2] = (
            torch.arange(w, dtype=torch.float32).view(1, -1).expand(h, -1).reshape(-1)
        )

        sample_ids[start : start + tl + il] = i
        adaln_txt_list.append(torch.full((tl,), i, dtype=torch.long))
        adaln_img_list.append(torch.full((il,), i, dtype=torch.long))

        start += tl + il

    adaln_select_ids_img = torch.cat(adaln_img_list, dim=0)
    adaln_select_ids_txt = torch.cat(adaln_txt_list, dim=0)

    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32)
    cu_seqlens[1:] = sample_seqlens.cumsum(0)

    return PackedSeqParams(
        modality_ids=modality_ids,
        sample_ids=sample_ids,
        adaln_select_ids_img=adaln_select_ids_img,
        adaln_select_ids_txt=adaln_select_ids_txt,
        pos_ids=pos_ids,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=sample_seqlens.max().item(),
        max_seqlen_kv=sample_seqlens.max().item(),
    )


# ---------------------------------------------------------------------------
# Packed modulation helpers (following LongCat multi_modulate / multi_gate)
# ---------------------------------------------------------------------------


def multi_modulate(x: torch.Tensor, factors: torch.Tensor, select_ids: torch.Tensor) -> torch.Tensor:
    """Apply per-token shift/scale modulation. factors: [2, B, D], select_ids: [S]."""
    shifts, scales = factors.index_select(1, select_ids)
    return shifts + x * (1 + scales)


def multi_gate(x: torch.Tensor, factor: torch.Tensor, select_ids: torch.Tensor) -> torch.Tensor:
    """Apply per-token gating. factor: [B, D], select_ids: [S]."""
    gates = factor.index_select(0, select_ids)
    return x * gates


# ---------------------------------------------------------------------------
# Embedding utilities
# ---------------------------------------------------------------------------


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1,
    scale: float = 1,
    max_period: int = 10000,
) -> torch.Tensor:
    assert len(timesteps.shape) == 1
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


def get_1d_rotary_pos_embed(
    dim, pos, theta=10000.0, use_real=False, repeat_interleave_real=True, freqs_dtype=torch.float32
):
    assert dim % 2 == 0
    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=pos.device) / dim))
    freqs = torch.outer(pos, freqs)
    if use_real and repeat_interleave_real:
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
        return freqs_cos, freqs_sin
    elif use_real:
        freqs_cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).float()
        freqs_sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).float()
        return freqs_cos, freqs_sin
    else:
        return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb_pack(x: torch.Tensor, freqs_cis: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Apply rotary embeddings to packed [S, H, D] tensor."""
    cos, sin = freqs_cis
    x_view = x.view(*x.shape[:-1], -1, 2)
    x_real, x_imag = x_view[..., 0], x_view[..., 1]
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(2)
    cos = cos.unsqueeze(1).to(x.device)
    sin = sin.unsqueeze(1).to(x.device)
    return (x * cos + x_rotated * sin).to(x.dtype)


def build_modality_mix_input(vision_input, txt_input, modality_id):
    """Interleave vision and text inputs based on modality_ids. From LongCat utils."""
    v_t, t_t = vision_input.shape[0], txt_input.shape[0]
    mix_length = modality_id.shape[0]
    assert v_t + t_t == mix_length
    if vision_input.ndim == 2:
        mix_input = torch.zeros(
            mix_length, vision_input.shape[-1], device=vision_input.device, dtype=vision_input.dtype
        )
    elif vision_input.ndim == 3:
        mix_input = torch.zeros(
            mix_length,
            vision_input.shape[-2],
            vision_input.shape[-1],
            device=vision_input.device,
            dtype=vision_input.dtype,
        )
    else:
        raise ValueError(f"Invalid dim: {vision_input.ndim}")
    mix_input[modality_id == 1] = vision_input
    mix_input[modality_id == 0] = txt_input
    return mix_input


# ---------------------------------------------------------------------------
# Timestep / Guidance Embedding modules (match diffusers weight names)
# ---------------------------------------------------------------------------


class Timesteps(nn.Module):
    def __init__(self, num_channels, flip_sin_to_cos, downscale_freq_shift):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift

    def forward(self, timesteps):
        return get_timestep_embedding(timesteps, self.num_channels, self.flip_sin_to_cos, self.downscale_freq_shift)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels, time_embed_dim, sample_proj_bias=True):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, sample_proj_bias)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, sample_proj_bias)

    def forward(self, sample):
        return self.linear_2(self.act(self.linear_1(sample)))


# ---------------------------------------------------------------------------
# Flux2 sub-modules — packed varlen versions
# ---------------------------------------------------------------------------


class Flux2SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_fn = nn.SiLU()

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return self.gate_fn(x1) * x2


class Flux2FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=3.0, bias=False):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = dim_out or dim
        self.linear_in = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.act_fn = Flux2SwiGLU()
        self.linear_out = nn.Linear(inner_dim, dim_out, bias=bias)

    def forward(self, x):
        return self.linear_out(self.act_fn(self.linear_in(x)))


class Flux2Attention(nn.Module):
    """Joint attention for double-stream blocks — packed varlen."""

    def __init__(
        self,
        query_dim,
        heads=8,
        dim_head=64,
        bias=False,
        added_kv_proj_dim=None,
        added_proj_bias=False,
        out_bias=False,
        eps=1e-6,
        out_dim=None,
    ):
        super().__init__()
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.heads = out_dim // dim_head if out_dim is not None else heads
        self.head_dim = dim_head
        self.out_dim = out_dim if out_dim is not None else query_dim

        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.norm_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, self.out_dim, bias=out_bias), nn.Dropout(0.0)])

        if added_kv_proj_dim is not None:
            self.added_kv_proj_dim = added_kv_proj_dim
            self.norm_added_q = nn.RMSNorm(dim_head, eps=eps)
            self.norm_added_k = nn.RMSNorm(dim_head, eps=eps)
            self.add_q_proj = nn.Linear(added_kv_proj_dim, self.inner_dim, bias=added_proj_bias)
            self.add_k_proj = nn.Linear(added_kv_proj_dim, self.inner_dim, bias=added_proj_bias)
            self.add_v_proj = nn.Linear(added_kv_proj_dim, self.inner_dim, bias=added_proj_bias)
            self.to_add_out = nn.Linear(self.inner_dim, query_dim, bias=out_bias)
        else:
            self.added_kv_proj_dim = None

    def forward(self, hidden_states, encoder_hidden_states=None, image_rotary_emb=None, packed_seq_params=None):
        # hidden_states: [S_img, D], encoder_hidden_states: [S_txt, D]
        query = self.to_q(hidden_states).unflatten(-1, (self.heads, -1))
        key = self.to_k(hidden_states).unflatten(-1, (self.heads, -1))
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))
        query = self.norm_q(query)
        key = self.norm_k(key)

        if self.added_kv_proj_dim is not None and encoder_hidden_states is not None:
            enc_q = self.norm_added_q(self.add_q_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1)))
            enc_k = self.norm_added_k(self.add_k_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1)))
            enc_v = self.add_v_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1))

            # Interleave text+image via modality_ids
            query = build_modality_mix_input(query, enc_q, packed_seq_params.modality_ids)
            key = build_modality_mix_input(key, enc_k, packed_seq_params.modality_ids)
            value = build_modality_mix_input(value, enc_v, packed_seq_params.modality_ids)

        if image_rotary_emb is not None:
            query = apply_rotary_emb_pack(query, image_rotary_emb)
            key = apply_rotary_emb_pack(key, image_rotary_emb)

        # varlen flash attention: [S, H, D]
        attn_output = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=packed_seq_params.cu_seqlens_q,
            cu_seqlens_k=packed_seq_params.cu_seqlens_kv,
            max_seqlen_q=packed_seq_params.max_seqlen_q,
            max_seqlen_k=packed_seq_params.max_seqlen_kv,
            dropout_p=0.0,
        )
        attn_output = attn_output.flatten(1, 2).to(query.dtype)

        if encoder_hidden_states is not None and self.added_kv_proj_dim is not None:
            enc_out = attn_output[packed_seq_params.modality_ids == 0]
            img_out = attn_output[packed_seq_params.modality_ids == 1]
            img_out = self.to_out[1](self.to_out[0](img_out))
            enc_out = self.to_add_out(enc_out)
            return img_out, enc_out
        else:
            return self.to_out[1](self.to_out[0](attn_output))


class Flux2ParallelSelfAttention(nn.Module):
    """Parallel self-attention + FF for single-stream blocks — packed varlen."""

    def __init__(
        self,
        query_dim,
        heads=8,
        dim_head=64,
        bias=False,
        out_bias=False,
        eps=1e-6,
        out_dim=None,
        mlp_ratio=3.0,
        mlp_mult_factor=2,
    ):
        super().__init__()
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.heads = out_dim // dim_head if out_dim is not None else heads
        self.head_dim = dim_head
        self.out_dim = out_dim if out_dim is not None else query_dim
        self.mlp_hidden_dim = int(query_dim * mlp_ratio)
        self.mlp_mult_factor = mlp_mult_factor

        self.to_qkv_mlp_proj = nn.Linear(
            query_dim, self.inner_dim * 3 + self.mlp_hidden_dim * mlp_mult_factor, bias=bias
        )
        self.mlp_act_fn = Flux2SwiGLU()
        self.norm_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps)
        self.to_out = nn.Linear(self.inner_dim + self.mlp_hidden_dim, self.out_dim, bias=out_bias)

    def forward(self, hidden_states, image_rotary_emb=None, packed_seq_params=None):
        # hidden_states: [S_total, D] (text+image interleaved)
        projected = self.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden = torch.split(
            projected, [3 * self.inner_dim, self.mlp_hidden_dim * self.mlp_mult_factor], dim=-1
        )
        query, key, value = qkv.chunk(3, dim=-1)

        query = self.norm_q(query.unflatten(-1, (self.heads, -1)))
        key = self.norm_k(key.unflatten(-1, (self.heads, -1)))
        # ``chunk`` leaves value non-contiguous (token stride = 3 * inner_dim); the flash-attn varlen
        # kernel overflows its 32-bit address math on such views once S_total is large enough.
        value = value.unflatten(-1, (self.heads, -1)).contiguous()

        if image_rotary_emb is not None:
            query = apply_rotary_emb_pack(query, image_rotary_emb)
            key = apply_rotary_emb_pack(key, image_rotary_emb)

        attn_output = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=packed_seq_params.cu_seqlens_q,
            cu_seqlens_k=packed_seq_params.cu_seqlens_kv,
            max_seqlen_q=packed_seq_params.max_seqlen_q,
            max_seqlen_k=packed_seq_params.max_seqlen_kv,
            dropout_p=0.0,
        )
        attn_output = attn_output.flatten(1, 2).to(query.dtype)
        mlp_hidden = self.mlp_act_fn(mlp_hidden)
        return self.to_out(torch.cat([attn_output, mlp_hidden], dim=-1))


class Flux2TransformerBlock(nn.Module):
    """Double-stream block — packed varlen with shared modulation."""

    def __init__(self, dim, num_attention_heads, attention_head_dim, mlp_ratio=3.0, eps=1e-6, bias=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.norm1_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux2Attention(
            query_dim=dim,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=bias,
            added_proj_bias=bias,
            out_bias=bias,
            eps=eps,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff = Flux2FeedForward(dim=dim, dim_out=dim, mult=mlp_ratio, bias=bias)
        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.ff_context = Flux2FeedForward(dim=dim, dim_out=dim, mult=mlp_ratio, bias=bias)

    def forward(
        self, hidden_states, encoder_hidden_states, mod_img, mod_txt, image_rotary_emb=None, packed_seq_params=None
    ):
        # mod_img: [6, B, D], mod_txt: [6, B, D]
        # hidden_states: [S_img, D], encoder_hidden_states: [S_txt, D]
        img_ids = packed_seq_params.adaln_select_ids_img
        txt_ids = packed_seq_params.adaln_select_ids_txt

        # Image stream: norm + modulate
        norm_hs = multi_modulate(self.norm1(hidden_states), mod_img[:2], img_ids)
        # Text stream: norm + modulate
        norm_enc = multi_modulate(self.norm1_context(encoder_hidden_states), mod_txt[:2], txt_ids)

        # Joint attention
        attn_out, ctx_attn_out = self.attn(
            hidden_states=norm_hs,
            encoder_hidden_states=norm_enc,
            image_rotary_emb=image_rotary_emb,
            packed_seq_params=packed_seq_params,
        )

        # Image residual + FF
        hidden_states = hidden_states + multi_gate(attn_out, mod_img[2], img_ids)
        norm_hs = multi_modulate(self.norm2(hidden_states), mod_img[3:5], img_ids)
        hidden_states = hidden_states + multi_gate(self.ff(norm_hs), mod_img[5], img_ids)

        # Text residual + FF
        encoder_hidden_states = encoder_hidden_states + multi_gate(ctx_attn_out, mod_txt[2], txt_ids)
        norm_enc = multi_modulate(self.norm2_context(encoder_hidden_states), mod_txt[3:5], txt_ids)
        encoder_hidden_states = encoder_hidden_states + multi_gate(self.ff_context(norm_enc), mod_txt[5], txt_ids)

        return encoder_hidden_states, hidden_states


class Flux2SingleTransformerBlock(nn.Module):
    """Single-stream block — packed varlen with shared modulation."""

    def __init__(self, dim, num_attention_heads, attention_head_dim, mlp_ratio=3.0, eps=1e-6, bias=False):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux2ParallelSelfAttention(
            query_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=bias,
            out_bias=bias,
            eps=eps,
            mlp_ratio=mlp_ratio,
            mlp_mult_factor=2,
        )

    def forward(self, hidden_states, encoder_hidden_states, mod_single, image_rotary_emb=None, packed_seq_params=None):
        # mod_single: [3, B, D]
        # hidden_states: [S_img, D], encoder_hidden_states: [S_txt, D]
        sample_ids = packed_seq_params.sample_ids

        # Interleave text + image
        mixed = build_modality_mix_input(hidden_states, encoder_hidden_states, packed_seq_params.modality_ids)
        residual = mixed

        # Norm + modulate
        normed = multi_modulate(self.norm(mixed), mod_single[:2], sample_ids)

        # Parallel attn + FF
        attn_out = self.attn(
            hidden_states=normed, image_rotary_emb=image_rotary_emb, packed_seq_params=packed_seq_params
        )

        mixed = residual + multi_gate(attn_out, mod_single[2], sample_ids)

        # Split back to text and image
        encoder_hidden_states = mixed[packed_seq_params.modality_ids == 0]
        hidden_states = mixed[packed_seq_params.modality_ids == 1]
        return encoder_hidden_states, hidden_states


class Flux2PosEmbed(nn.Module):
    def __init__(self, theta, axes_dim):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids):
        cos_out, sin_out = [], []
        pos = ids.float()
        freqs_dtype = torch.float32 if ids.device.type in ("mps", "npu") else torch.float64
        for i in range(len(self.axes_dim)):
            cos, sin = get_1d_rotary_pos_embed(
                self.axes_dim[i],
                pos[..., i],
                theta=self.theta,
                repeat_interleave_real=True,
                use_real=True,
                freqs_dtype=freqs_dtype,
            )
            cos_out.append(cos)
            sin_out.append(sin)
        return torch.cat(cos_out, dim=-1).to(ids.device), torch.cat(sin_out, dim=-1).to(ids.device)


class Flux2TimestepGuidanceEmbeddings(nn.Module):
    def __init__(self, in_channels=256, embedding_dim=6144, bias=False, guidance_embeds=True):
        super().__init__()
        self.guidance_embeds = guidance_embeds
        self.time_proj = Timesteps(num_channels=in_channels, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(
            in_channels=in_channels, time_embed_dim=embedding_dim, sample_proj_bias=bias
        )
        if guidance_embeds:
            self.guidance_embedder = TimestepEmbedding(
                in_channels=in_channels, time_embed_dim=embedding_dim, sample_proj_bias=bias
            )

    def forward(self, timestep, guidance=None):
        t_proj = self.time_proj(timestep)
        t_emb = self.timestep_embedder(t_proj.to(timestep.dtype))
        if self.guidance_embeds and guidance is not None:
            g_proj = self.time_proj(guidance)
            return t_emb + self.guidance_embedder(g_proj.to(guidance.dtype))
        return t_emb


class Flux2Modulation(nn.Module):
    """Shared modulation: SiLU + Linear -> [B, 3*mod_param_sets*D]."""

    def __init__(self, dim, mod_param_sets=2, bias=False):
        super().__init__()
        self.mod_param_sets = mod_param_sets
        self.linear = nn.Linear(dim, dim * 3 * mod_param_sets, bias=bias)
        self.act_fn = nn.SiLU()

    def forward(self, temb):
        # Returns: [3*mod_param_sets, B, D]  (for multi_modulate / multi_gate)
        mod = self.linear(self.act_fn(temb))  # [B, 3*sets*D]
        D = temb.shape[-1]
        return rearrange(mod, "b (n d) -> n b d", n=3 * self.mod_param_sets, d=D)


class AdaLayerNormContinuous(nn.Module):
    def __init__(self, embedding_dim, conditioning_embedding_dim, elementwise_affine=False, eps=1e-6, bias=False):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim * 2, bias=bias)
        self.norm = nn.LayerNorm(embedding_dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x, conditioning_embedding, select_ids=None):
        emb = self.linear(self.silu(conditioning_embedding).to(x.dtype))  # [B, 2*D]
        scale, shift = torch.chunk(emb, 2, dim=1)  # [B, D] each
        if select_ids is not None:
            # packed mode: [S, D]
            scale = scale.index_select(0, select_ids)
            shift = shift.index_select(0, select_ids)
            return self.norm(x) * (1 + scale) + shift
        else:
            return self.norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


@dataclass
class Flux2KleinOutput(ModelOutput):
    sample: torch.Tensor = None


class Flux2KleinModel(PreTrainedModel):
    config_class = Flux2KleinConfig
    supports_gradient_checkpointing = True
    _no_split_modules = ["Flux2TransformerBlock", "Flux2SingleTransformerBlock"]
    _supports_flash_attn = True
    _supports_flash_attn_2 = True

    def __init__(self, config: Flux2KleinConfig, **kwargs):
        super().__init__(config)
        self.out_channels = config.out_channels or config.in_channels
        self.inner_dim = config.num_attention_heads * config.attention_head_dim

        self.pos_embed = Flux2PosEmbed(theta=config.rope_theta, axes_dim=config.axes_dims_rope)
        self.time_guidance_embed = Flux2TimestepGuidanceEmbeddings(
            in_channels=config.timestep_guidance_channels,
            embedding_dim=self.inner_dim,
            bias=False,
            guidance_embeds=config.guidance_embeds,
        )

        self.double_stream_modulation_img = Flux2Modulation(self.inner_dim, mod_param_sets=2, bias=False)
        self.double_stream_modulation_txt = Flux2Modulation(self.inner_dim, mod_param_sets=2, bias=False)
        self.single_stream_modulation = Flux2Modulation(self.inner_dim, mod_param_sets=1, bias=False)

        self.x_embedder = nn.Linear(config.in_channels, self.inner_dim, bias=False)
        self.context_embedder = nn.Linear(config.joint_attention_dim, self.inner_dim, bias=False)

        self.transformer_blocks = nn.ModuleList(
            [
                Flux2TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=config.num_attention_heads,
                    attention_head_dim=config.attention_head_dim,
                    mlp_ratio=config.mlp_ratio,
                    eps=config.eps,
                    bias=False,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.single_transformer_blocks = nn.ModuleList(
            [
                Flux2SingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=config.num_attention_heads,
                    attention_head_dim=config.attention_head_dim,
                    mlp_ratio=config.mlp_ratio,
                    eps=config.eps,
                    bias=False,
                )
                for _ in range(config.num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=config.eps, bias=False
        )
        self.proj_out = nn.Linear(
            self.inner_dim, config.patch_size * config.patch_size * self.out_channels, bias=False
        )
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,  # [S_img, in_channels] packed image tokens
        encoder_hidden_states: torch.Tensor = None,  # [S_txt, joint_attention_dim] packed text tokens
        timestep: torch.LongTensor = None,  # [B]
        guidance: torch.Tensor = None,  # [B] or None
        return_dict: bool = True,
        packed_seq_params: PackedSeqParams = None,
    ) -> Union[torch.Tensor, Flux2KleinOutput]:
        # 1. Timestep/guidance embedding → per-sample temb [B, D]
        timestep = timestep.to(hidden_states.dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        temb = self.time_guidance_embed(timestep, guidance)  # [B, D]

        # 2. Shared modulation: [6, B, D] for double-stream, [3, B, D] for single-stream
        mod_img = self.double_stream_modulation_img(temb)  # [6, B, D]
        mod_txt = self.double_stream_modulation_txt(temb)  # [6, B, D]
        mod_single = self.single_stream_modulation(temb)  # [3, B, D]

        # 3. Input projections
        hidden_states = self.x_embedder(hidden_states)  # [S_img, D]
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)  # [S_txt, D]

        # 4. RoPE from pos_ids
        image_rotary_emb = self.pos_embed(packed_seq_params.pos_ids)  # ([S_total, D], [S_total, D])

        # 5. Double-stream blocks
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                encoder_hidden_states, hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    mod_img,
                    mod_txt,
                    image_rotary_emb,
                    packed_seq_params=packed_seq_params,
                )
            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    mod_img,
                    mod_txt,
                    image_rotary_emb,
                    packed_seq_params=packed_seq_params,
                )

        # 6. Single-stream blocks
        for block in self.single_transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                encoder_hidden_states, hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    mod_single,
                    image_rotary_emb,
                    packed_seq_params=packed_seq_params,
                )
            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    mod_single,
                    image_rotary_emb,
                    packed_seq_params=packed_seq_params,
                )

        # 7. Output: norm + proj on image tokens only
        img_select_ids = packed_seq_params.adaln_select_ids_img
        hidden_states = self.norm_out(hidden_states, temb, select_ids=img_select_ids)
        output = self.proj_out(hidden_states)

        if not return_dict:
            return (output,)
        return Flux2KleinOutput(sample=output)
