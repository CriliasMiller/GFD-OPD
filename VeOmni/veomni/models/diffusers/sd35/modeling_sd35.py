"""
Stable Diffusion 3.5 transformer (MMDiT-X) for VeOmni — packed sequence (varlen) implementation.

Module / parameter names match diffusers ``SD3Transformer2DModel`` exactly so an
unconverted diffusers checkpoint loads via ``model.load_state_dict(diffusers_state_dict)``.

Packed mode:
    hidden_states: List[Tensor (1, in_channels, H_i, W_i)]   — VAE latents (per sample, variable spatial size)
    encoder_hidden_states: Tensor (S_txt, joint_attention_dim) — packed text tokens
    pooled_projections: Tensor (B, pooled_projection_dim)
    timestep: Tensor (B,)
    packed_seq_params: PackedSeqParams

Output:
    sample: Tensor (S_img_patched, patch² · out_channels)  — per-token velocity / noise prediction

Per-sample joint sequence ordering inside each cu_seqlens slot is **[image, text]**
(matching diffusers ``JointAttnProcessor2_0`` which concatenates ``[query, encoder_hidden_states_query_proj]``).

Follows the same packed-varlen design as ``veomni/models/diffusers/flux2klein/modeling_flux2klein.py``.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_sd35 import SD35Config


# ---------------------------------------------------------------------------
# PackedSeqParams
# ---------------------------------------------------------------------------


@dataclass
class PackedSeqParams:
    """Variable-length sequence metadata for SD3.5 joint + image-self attention.

    All tensors are 1-D except ``cu_seqlens_*`` which are [B+1].

    Per-sample slot ordering is **[image_tokens, text_tokens]**.
    """

    modality_ids: torch.Tensor  # [S_total]    — 0=text, 1=image
    sample_ids: torch.Tensor  # [S_total]    — sample index per token
    adaln_select_ids_img: torch.Tensor  # [S_img]      — sample index per image token
    adaln_select_ids_txt: torch.Tensor  # [S_txt]      — sample index per text token
    cu_seqlens_q: torch.Tensor  # [B+1]
    cu_seqlens_kv: torch.Tensor  # [B+1]
    cu_seqlens_img: torch.Tensor  # [B+1]        — image-only (for attn2)
    max_seqlen_q: int
    max_seqlen_kv: int
    max_seqlen_img: int
    image_grid_thw: torch.Tensor  # [B, 3]       — (T, H_patches, W_patches) per sample (T=1)

    def to(self, *args, **kwargs):
        for k, v in self.__dict__.items():
            if isinstance(v, torch.Tensor):
                setattr(self, k, v.to(*args, **kwargs))
        return self


def build_sd35_seq_params(
    image_grid_thw: torch.Tensor,
    txt_seqlens: torch.Tensor,
) -> PackedSeqParams:
    """
    Build PackedSeqParams for SD3.5 joint attention.

    Args:
        image_grid_thw: (B, 3) — [[1, h_p, w_p], ...]   patchified latent grid per sample
        txt_seqlens:    (B,)   — text sequence lengths per sample
    """
    B = image_grid_thw.shape[0]
    img_seqlens = image_grid_thw.prod(dim=-1).to(torch.long)  # [B]
    txt_seqlens = txt_seqlens.to(torch.long)
    sample_seqlens = img_seqlens + txt_seqlens  # [B]
    total = int(sample_seqlens.sum().item())

    modality_ids = torch.zeros(total, dtype=torch.long)
    sample_ids = torch.zeros(total, dtype=torch.long)

    adaln_img = []
    adaln_txt = []

    cursor = 0
    for i in range(B):
        il = int(img_seqlens[i].item())
        tl = int(txt_seqlens[i].item())
        # image first, then text
        modality_ids[cursor : cursor + il] = 1
        modality_ids[cursor + il : cursor + il + tl] = 0
        sample_ids[cursor : cursor + il + tl] = i
        adaln_img.append(torch.full((il,), i, dtype=torch.long))
        adaln_txt.append(torch.full((tl,), i, dtype=torch.long))
        cursor += il + tl

    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32)
    cu_seqlens[1:] = sample_seqlens.cumsum(0).to(torch.int32)

    cu_seqlens_img = torch.zeros(B + 1, dtype=torch.int32)
    cu_seqlens_img[1:] = img_seqlens.cumsum(0).to(torch.int32)

    return PackedSeqParams(
        modality_ids=modality_ids,
        sample_ids=sample_ids,
        adaln_select_ids_img=torch.cat(adaln_img, dim=0) if adaln_img else torch.zeros(0, dtype=torch.long),
        adaln_select_ids_txt=torch.cat(adaln_txt, dim=0) if adaln_txt else torch.zeros(0, dtype=torch.long),
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_img=cu_seqlens_img,
        max_seqlen_q=int(sample_seqlens.max().item()),
        max_seqlen_kv=int(sample_seqlens.max().item()),
        max_seqlen_img=int(img_seqlens.max().item()),
        image_grid_thw=image_grid_thw.to(torch.long),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    max_period: int = 10000,
) -> torch.Tensor:
    """Diffusers-compatible sinusoidal timestep embedding."""
    assert timesteps.ndim == 1
    half = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half - downscale_freq_shift)
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half:], emb[:, :half]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


def _get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, base_size: int, device=None) -> torch.Tensor:
    """2D sincos pos embed matching diffusers ``get_2d_sincos_pos_embed`` exactly.

    Returns shape (grid_size*grid_size, embed_dim).
    """
    grid_h = torch.arange(grid_size, device=device, dtype=torch.float32) / (grid_size / base_size)
    grid_w = torch.arange(grid_size, device=device, dtype=torch.float32) / (grid_size / base_size)
    # Note: diffusers uses meshgrid with indexing="xy" and order (grid_w, grid_h),
    # then reshapes to [2, 1, grid_size, grid_size].
    grid = torch.meshgrid(grid_w, grid_h, indexing="xy")
    grid = torch.stack(grid, dim=0).reshape(2, 1, grid_size, grid_size)
    # First index is grid[0] -> H positions, second is grid[1] -> W positions (per diffusers code).
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return torch.cat([emb_h, emb_w], dim=1)  # (H*W, D)


def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    omega = torch.arange(embed_dim // 2, device=pos.device, dtype=torch.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = torch.outer(pos, omega)  # (M, D/2)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1).float()


def build_modality_mix_input(
    img_input: torch.Tensor,
    txt_input: torch.Tensor,
    modality_id: torch.Tensor,
) -> torch.Tensor:
    """Interleave image (modality=1) and text (modality=0) tokens by modality_id.

    img_input:  [S_img, ...]
    txt_input:  [S_txt, ...]
    modality_id: [S_total]
    """
    s_total = modality_id.shape[0]
    rest = img_input.shape[1:]
    out = torch.empty((s_total,) + tuple(rest), device=img_input.device, dtype=img_input.dtype)
    out[modality_id == 1] = img_input
    out[modality_id == 0] = txt_input
    return out


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, select_ids: torch.Tensor) -> torch.Tensor:
    """LayerNorm-style modulation in packed form: x * (1+scale[s]) + shift[s]."""
    s = scale.index_select(0, select_ids)
    sh = shift.index_select(0, select_ids)
    return x * (1.0 + s) + sh


def _gate(x: torch.Tensor, gate: torch.Tensor, select_ids: torch.Tensor) -> torch.Tensor:
    g = gate.index_select(0, select_ids)
    return x * g


# ---------------------------------------------------------------------------
# Embedding modules — names match diffusers
# ---------------------------------------------------------------------------


class _Timesteps(nn.Module):
    def __init__(self, num_channels: int, flip_sin_to_cos: bool, downscale_freq_shift: float):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return get_timestep_embedding(timesteps, self.num_channels, self.flip_sin_to_cos, self.downscale_freq_shift)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, x):
        return self.linear_2(self.act(self.linear_1(x)))


class PixArtAlphaTextProjection(nn.Module):
    def __init__(self, in_features: int, hidden_size: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, hidden_size, bias=True)
        self.act_1 = nn.SiLU()
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x):
        return self.linear_2(self.act_1(self.linear_1(x)))


class CombinedTimestepTextProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int, pooled_projection_dim: int):
        super().__init__()
        self.time_proj = _Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0.0)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
        self.text_embedder = PixArtAlphaTextProjection(pooled_projection_dim, embedding_dim)

    def forward(self, timestep: torch.Tensor, pooled_projection: torch.Tensor) -> torch.Tensor:
        t_proj = self.time_proj(timestep)
        t_emb = self.timestep_embedder(t_proj.to(dtype=pooled_projection.dtype))
        p_emb = self.text_embedder(pooled_projection)
        return t_emb + p_emb


class PatchEmbed(nn.Module):
    """SD3-style PatchEmbed: 2x2 Conv2d patchify + cropped sincos pos_embed.

    Weight names match diffusers exactly:
      - ``proj`` (Conv2d)
      - ``pos_embed`` (buffer, shape [1, max_size², embed_dim])
    """

    def __init__(
        self,
        sample_size: int,
        patch_size: int,
        in_channels: int,
        embed_dim: int,
        pos_embed_max_size: int,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.pos_embed_max_size = pos_embed_max_size
        self.base_size = sample_size // patch_size

        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)
        pos = _get_2d_sincos_pos_embed(embed_dim, pos_embed_max_size, base_size=self.base_size)
        self.register_buffer("pos_embed", pos.float().unsqueeze(0), persistent=True)  # [1, max², D]

    def cropped_pos_embed(self, h_p: int, w_p: int) -> torch.Tensor:
        """Return centered crop of shape (1, h_p*w_p, D)."""
        if h_p > self.pos_embed_max_size or w_p > self.pos_embed_max_size:
            raise ValueError(f"PatchEmbed crop ({h_p},{w_p}) > pos_embed_max_size {self.pos_embed_max_size}")
        top = (self.pos_embed_max_size - h_p) // 2
        left = (self.pos_embed_max_size - w_p) // 2
        spatial = self.pos_embed.reshape(1, self.pos_embed_max_size, self.pos_embed_max_size, -1)
        spatial = spatial[:, top : top + h_p, left : left + w_p, :]
        return spatial.reshape(1, -1, spatial.shape[-1])

    def forward(self, latents: List[torch.Tensor]) -> torch.Tensor:
        """latents: List[Tensor (1, in_channels, H_lat, W_lat)] (per sample, variable size).

        Returns packed [S_img, embed_dim].
        """
        outs = []
        for latent in latents:
            x = self.proj(latent)  # (1, D, h_p, w_p)
            _, _, h_p, w_p = x.shape
            x = x.flatten(2).transpose(1, 2)  # (1, h_p*w_p, D)
            pos = self.cropped_pos_embed(h_p, w_p).to(x.dtype)
            x = x + pos
            outs.append(x.squeeze(0))
        return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# AdaLayerNorm modules
# ---------------------------------------------------------------------------


class AdaLayerNormZero(nn.Module):
    """SD3 normal block AdaLN-Zero. Outputs (norm_x, gate_msa, shift_mlp, scale_mlp, gate_mlp).

    Weight name: ``linear`` (out: 6*dim).
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=True)
        self.norm = nn.LayerNorm(embedding_dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x_packed: torch.Tensor, temb: torch.Tensor, select_ids: torch.Tensor):
        emb = self.linear(self.silu(temb))  # [B, 6D]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=1)
        x = self.norm(x_packed)
        x = _modulate(x, shift_msa, scale_msa, select_ids)
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class SD35AdaLayerNormZeroX(nn.Module):
    """SD3.5 dual-attention AdaLN-Zero-X. Outputs include a second modulated stream.

    Weight name: ``linear`` (out: 9*dim).
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 9 * embedding_dim, bias=True)
        self.norm = nn.LayerNorm(embedding_dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x_packed: torch.Tensor, temb: torch.Tensor, select_ids: torch.Tensor):
        emb = self.linear(self.silu(temb))  # [B, 9D]
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_msa2, scale_msa2, gate_msa2) = (
            emb.chunk(9, dim=1)
        )
        normed = self.norm(x_packed)
        x = _modulate(normed, shift_msa, scale_msa, select_ids)
        x2 = _modulate(normed, shift_msa2, scale_msa2, select_ids)
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp, x2, gate_msa2


class AdaLayerNormContinuousContext(nn.Module):
    """``norm1_context`` for the last (context_pre_only) block.

    Diffusers spec: ``AdaLayerNormContinuous(elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm")``.
    Weight name: ``linear`` (out: 2*dim, bias=True).
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 2 * embedding_dim, bias=True)
        self.norm = nn.LayerNorm(embedding_dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x_packed: torch.Tensor, temb: torch.Tensor, select_ids: torch.Tensor):
        emb = self.linear(self.silu(temb).to(x_packed.dtype))
        scale, shift = emb.chunk(2, dim=1)
        x = _modulate(self.norm(x_packed), shift, scale, select_ids)
        return x


class AdaLayerNormContinuousOut(nn.Module):
    """``norm_out`` (final layer before proj_out)."""

    def __init__(self, embedding_dim: int, conditioning_dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_dim, embedding_dim * 2, bias=True)
        self.norm = nn.LayerNorm(embedding_dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x_packed: torch.Tensor, temb: torch.Tensor, select_ids: torch.Tensor):
        emb = self.linear(self.silu(temb).to(x_packed.dtype))
        scale, shift = emb.chunk(2, dim=1)
        return _modulate(self.norm(x_packed), shift, scale, select_ids)


# ---------------------------------------------------------------------------
# Joint Attention (varlen)
# ---------------------------------------------------------------------------


class JointAttention(nn.Module):
    """Joint self-attention used in every SD3 block.

    Computes Q/K/V on both the image stream (``to_q/k/v``) and the text stream
    (``add_q/k/v_proj``), interleaves per ``modality_id`` so each cu_seqlens slot
    contains a sample's image + text tokens, runs varlen flash attention, and
    splits results back to the two streams.

    Weight names match diffusers ``Attention`` exactly when constructed with
    ``added_kv_proj_dim``, ``qk_norm="rms_norm"``, ``context_pre_only=False/True``.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        qk_norm: str = "rms_norm",
        context_pre_only: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner_dim = heads * head_dim
        self.context_pre_only = context_pre_only

        # Image stream Q/K/V
        self.to_q = nn.Linear(dim, inner_dim, bias=True)
        self.to_k = nn.Linear(dim, inner_dim, bias=True)
        self.to_v = nn.Linear(dim, inner_dim, bias=True)
        # Text stream Q/K/V (added_kv_proj_dim path)
        self.add_q_proj = nn.Linear(dim, inner_dim, bias=True)
        self.add_k_proj = nn.Linear(dim, inner_dim, bias=True)
        self.add_v_proj = nn.Linear(dim, inner_dim, bias=True)

        if qk_norm == "rms_norm":
            self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
            self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
            self.norm_added_q = nn.RMSNorm(head_dim, eps=1e-6)
            self.norm_added_k = nn.RMSNorm(head_dim, eps=1e-6)
        elif qk_norm is None:
            self.norm_q = nn.Identity()
            self.norm_k = nn.Identity()
            self.norm_added_q = nn.Identity()
            self.norm_added_k = nn.Identity()
        else:
            raise NotImplementedError(f"qk_norm={qk_norm} not supported")

        # Image stream output
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim, bias=True), nn.Dropout(0.0)])
        # Text stream output (skipped when context_pre_only)
        if not context_pre_only:
            self.to_add_out = nn.Linear(inner_dim, dim, bias=True)

    def forward(
        self,
        hidden_states_img: torch.Tensor,  # [S_img, D]
        hidden_states_txt: torch.Tensor,  # [S_txt, D]
        packed_seq_params: PackedSeqParams,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        H, hd = self.heads, self.head_dim

        q_img = self.norm_q(self.to_q(hidden_states_img).unflatten(-1, (H, hd)))
        k_img = self.norm_k(self.to_k(hidden_states_img).unflatten(-1, (H, hd)))
        v_img = self.to_v(hidden_states_img).unflatten(-1, (H, hd))

        q_txt = self.norm_added_q(self.add_q_proj(hidden_states_txt).unflatten(-1, (H, hd)))
        k_txt = self.norm_added_k(self.add_k_proj(hidden_states_txt).unflatten(-1, (H, hd)))
        v_txt = self.add_v_proj(hidden_states_txt).unflatten(-1, (H, hd))

        modality_ids = packed_seq_params.modality_ids
        q = build_modality_mix_input(q_img, q_txt, modality_ids)
        k = build_modality_mix_input(k_img, k_txt, modality_ids)
        v = build_modality_mix_input(v_img, v_txt, modality_ids)

        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=packed_seq_params.cu_seqlens_q,
            cu_seqlens_k=packed_seq_params.cu_seqlens_kv,
            max_seqlen_q=packed_seq_params.max_seqlen_q,
            max_seqlen_k=packed_seq_params.max_seqlen_kv,
            dropout_p=0.0,
        )  # [S_total, H, hd]
        out = out.flatten(1, 2).to(q.dtype)  # [S_total, inner_dim]

        out_img = out[modality_ids == 1]
        out_txt = out[modality_ids == 0]

        out_img = self.to_out[1](self.to_out[0](out_img))
        if self.context_pre_only:
            return out_img, None
        out_txt = self.to_add_out(out_txt)
        return out_img, out_txt


class ImageSelfAttention(nn.Module):
    """``attn2`` — image-only self-attention used in dual_attention layers.

    No add_*_proj. Weight names match diffusers ``Attention(qk_norm='rms_norm')``.
    """

    def __init__(self, dim: int, heads: int, head_dim: int, qk_norm: str = "rms_norm"):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner_dim = heads * head_dim

        self.to_q = nn.Linear(dim, inner_dim, bias=True)
        self.to_k = nn.Linear(dim, inner_dim, bias=True)
        self.to_v = nn.Linear(dim, inner_dim, bias=True)

        if qk_norm == "rms_norm":
            self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
            self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
        elif qk_norm is None:
            self.norm_q = nn.Identity()
            self.norm_k = nn.Identity()
        else:
            raise NotImplementedError(f"qk_norm={qk_norm} not supported")

        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim, bias=True), nn.Dropout(0.0)])

    def forward(self, hidden_states_img: torch.Tensor, packed_seq_params: PackedSeqParams) -> torch.Tensor:
        H, hd = self.heads, self.head_dim
        q = self.norm_q(self.to_q(hidden_states_img).unflatten(-1, (H, hd)))
        k = self.norm_k(self.to_k(hidden_states_img).unflatten(-1, (H, hd)))
        v = self.to_v(hidden_states_img).unflatten(-1, (H, hd))
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=packed_seq_params.cu_seqlens_img,
            cu_seqlens_k=packed_seq_params.cu_seqlens_img,
            max_seqlen_q=packed_seq_params.max_seqlen_img,
            max_seqlen_k=packed_seq_params.max_seqlen_img,
            dropout_p=0.0,
        )
        out = out.flatten(1, 2).to(q.dtype)
        return self.to_out[1](self.to_out[0](out))


# ---------------------------------------------------------------------------
# FeedForward — matches diffusers FeedForward(activation_fn="gelu-approximate")
# ---------------------------------------------------------------------------


class _GELUProj(nn.Module):
    """Linear -> GELU(approx="tanh"). Diffusers ``GELU`` module.

    Weight name: ``proj``.
    """

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=True)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    """Diffusers ``FeedForward(dim, dim_out, activation_fn='gelu-approximate', mult=4)``.

    Submodule names: ``net.0`` = GELU (with ``proj``), ``net.1`` = Dropout, ``net.2`` = Linear.
    """

    def __init__(self, dim: int, dim_out: Optional[int] = None, mult: int = 4):
        super().__init__()
        inner = dim * mult
        dim_out = dim_out if dim_out is not None else dim
        self.net = nn.ModuleList(
            [
                _GELUProj(dim, inner),
                nn.Dropout(0.0),
                nn.Linear(inner, dim_out, bias=True),
            ]
        )

    def forward(self, x):
        for m in self.net:
            x = m(x)
        return x


# ---------------------------------------------------------------------------
# Joint Transformer Block
# ---------------------------------------------------------------------------


class JointTransformerBlock(nn.Module):
    """SD3 / SD3.5 MMDiT-X joint block — packed varlen.

    Submodule layout matches diffusers ``JointTransformerBlock`` exactly:
      norm1, norm1_context, attn, [attn2 if use_dual_attention],
      norm2, ff, [norm2_context, ff_context if not context_pre_only]
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
        use_dual_attention: bool = False,
    ):
        super().__init__()
        self.context_pre_only = context_pre_only
        self.use_dual_attention = use_dual_attention

        if use_dual_attention:
            self.norm1 = SD35AdaLayerNormZeroX(dim)
        else:
            self.norm1 = AdaLayerNormZero(dim)

        if context_pre_only:
            self.norm1_context = AdaLayerNormContinuousContext(dim)
        else:
            self.norm1_context = AdaLayerNormZero(dim)

        self.attn = JointAttention(
            dim=dim,
            heads=num_attention_heads,
            head_dim=attention_head_dim,
            qk_norm=qk_norm,
            context_pre_only=context_pre_only,
        )

        if use_dual_attention:
            self.attn2 = ImageSelfAttention(
                dim=dim,
                heads=num_attention_heads,
                head_dim=attention_head_dim,
                qk_norm=qk_norm,
            )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim)

        if not context_pre_only:
            self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_context = FeedForward(dim=dim, dim_out=dim)

    def forward(
        self,
        hidden_states_img: torch.Tensor,  # [S_img, D]
        hidden_states_txt: torch.Tensor,  # [S_txt, D]
        temb: torch.Tensor,  # [B, D]
        packed_seq_params: PackedSeqParams,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_ids = packed_seq_params.adaln_select_ids_img
        txt_ids = packed_seq_params.adaln_select_ids_txt

        # ---- Norm + modulate image stream ----
        if self.use_dual_attention:
            (norm_img, gate_msa, shift_mlp, scale_mlp, gate_mlp, norm_img2, gate_msa2) = self.norm1(
                hidden_states_img, temb, img_ids
            )
        else:
            norm_img, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states_img, temb, img_ids)

        # ---- Norm + modulate text stream ----
        if self.context_pre_only:
            norm_txt = self.norm1_context(hidden_states_txt, temb, txt_ids)
            c_gate_msa = c_shift_mlp = c_scale_mlp = c_gate_mlp = None
        else:
            norm_txt, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(
                hidden_states_txt, temb, txt_ids
            )

        # ---- Joint attention ----
        attn_out_img, attn_out_txt = self.attn(norm_img, norm_txt, packed_seq_params)

        # ---- Image stream: residual + (optional dual self-attn) + FF ----
        hidden_states_img = hidden_states_img + _gate(attn_out_img, gate_msa, img_ids)

        if self.use_dual_attention:
            attn2_out = self.attn2(norm_img2, packed_seq_params)
            hidden_states_img = hidden_states_img + _gate(attn2_out, gate_msa2, img_ids)

        norm_img = self.norm2(hidden_states_img)
        norm_img = _modulate(norm_img, shift_mlp, scale_mlp, img_ids)
        ff_out = self.ff(norm_img)
        hidden_states_img = hidden_states_img + _gate(ff_out, gate_mlp, img_ids)

        # ---- Text stream: residual + FF (skip if pre_only) ----
        if self.context_pre_only:
            hidden_states_txt = None
        else:
            hidden_states_txt = hidden_states_txt + _gate(attn_out_txt, c_gate_msa, txt_ids)
            norm_txt = self.norm2_context(hidden_states_txt)
            norm_txt = _modulate(norm_txt, c_shift_mlp, c_scale_mlp, txt_ids)
            ff_ctx_out = self.ff_context(norm_txt)
            hidden_states_txt = hidden_states_txt + _gate(ff_ctx_out, c_gate_mlp, txt_ids)

        return hidden_states_txt, hidden_states_img


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


@dataclass
class SD35Output(ModelOutput):
    sample: torch.Tensor = None


class SD35Model(PreTrainedModel):
    config_class = SD35Config
    supports_gradient_checkpointing = True
    _no_split_modules = ["JointTransformerBlock"]
    _supports_flash_attn = True
    _supports_flash_attn_2 = True

    def __init__(self, config: SD35Config, **kwargs):
        super().__init__(config)
        self.out_channels = config.out_channels if config.out_channels is not None else config.in_channels
        self.inner_dim = config.num_attention_heads * config.attention_head_dim
        if config.caption_projection_dim != self.inner_dim:
            # diffusers SD3 code uses caption_projection_dim as the inner dim of context_embedder
            # (always equals inner_dim for SD3.5). Keep the field for naming compatibility.
            pass

        self.pos_embed = PatchEmbed(
            sample_size=config.sample_size,
            patch_size=config.patch_size,
            in_channels=config.in_channels,
            embed_dim=self.inner_dim,
            pos_embed_max_size=config.pos_embed_max_size,
        )
        self.time_text_embed = CombinedTimestepTextProjEmbeddings(
            embedding_dim=self.inner_dim, pooled_projection_dim=config.pooled_projection_dim
        )
        self.context_embedder = nn.Linear(config.joint_attention_dim, config.caption_projection_dim, bias=True)

        dual_layers = {int(i) for i in (config.dual_attention_layers or [])}
        self.transformer_blocks = nn.ModuleList(
            [
                JointTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=config.num_attention_heads,
                    attention_head_dim=config.attention_head_dim,
                    context_pre_only=(i == config.num_layers - 1),
                    qk_norm=config.qk_norm,
                    use_dual_attention=(i in dual_layers),
                )
                for i in range(config.num_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuousOut(self.inner_dim, self.inner_dim)
        self.proj_out = nn.Linear(self.inner_dim, config.patch_size * config.patch_size * self.out_channels, bias=True)
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: Union[torch.Tensor, List[torch.Tensor]],
        encoder_hidden_states: torch.Tensor,  # [S_txt, joint_attention_dim]
        pooled_projections: torch.Tensor,  # [B, pooled_projection_dim]
        timestep: torch.Tensor,  # [B]
        packed_seq_params: PackedSeqParams,
        return_dict: bool = True,
    ) -> Union[Tuple[torch.Tensor], SD35Output]:
        """``hidden_states`` may be either a list of ``Tensor (1, in_channels, H, W)`` (per
        sample, variable shape) or a stacked ``Tensor (B, in_channels, H, W)`` when all
        samples share the same shape. The ``PatchEmbed`` always produces packed
        ``[S_img, inner_dim]``.
        """
        if isinstance(hidden_states, torch.Tensor):
            if hidden_states.ndim == 4:
                hidden_states = [hidden_states[i : i + 1] for i in range(hidden_states.shape[0])]
            else:
                raise ValueError(
                    f"hidden_states must be List[Tensor (1,C,H,W)] or Tensor (B,C,H,W), got shape {hidden_states.shape}"
                )

        # 1) Conditioning
        temb = self.time_text_embed(timestep, pooled_projections)  # [B, D]

        # 2) Image patchify + sincos pos embed → packed [S_img, D]
        hs_img = self.pos_embed(hidden_states)

        # 3) Text projection → packed [S_txt, D]
        hs_txt = self.context_embedder(encoder_hidden_states)

        # 4) Transformer blocks
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hs_txt, hs_img = self._gradient_checkpointing_func(
                    block,
                    hs_img,
                    hs_txt,
                    temb,
                    packed_seq_params,
                )
            else:
                hs_txt, hs_img = block(hs_img, hs_txt, temb, packed_seq_params)

        # 5) Final norm + projection on image tokens
        hs_img = self.norm_out(hs_img, temb, packed_seq_params.adaln_select_ids_img)
        out = self.proj_out(hs_img)  # [S_img, patch²·out_channels]

        if not return_dict:
            return (out,)
        return SD35Output(sample=out)
