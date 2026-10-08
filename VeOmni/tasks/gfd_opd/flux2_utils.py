from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Mistral3ForConditionalGeneration, Qwen3ForCausalLM

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.torch_parallelize import _to_empty_preserving_nonpersistent_buffers
from veomni.models.module_utils import init_empty_weights


# diffusers/pipelines/flux2/system_messages.py
MISTRAL3_SYSTEM_MESSAGE = (
    "You are an AI that reasons about image descriptions. You give structured "
    "responses focusing on object relationships, object\nattribution and actions "
    "without speculation."
)


def load_sharded_text_encoder(
    model_cls, path: str, dtype: torch.dtype, wrap_classes: List[str], device
) -> torch.nn.Module:
    """Build a frozen HF text encoder sharded with FSDP2.

    Rank 0 reads the full checkpoint through ``from_pretrained`` (so HF key remapping applies) and
    broadcasts shards; every other rank only ever holds its 1/N slice.
    """
    config = AutoConfig.from_pretrained(path)
    with init_empty_weights():
        model = model_cls._from_config(config, torch_dtype=dtype)
    model.requires_grad_(False)
    mesh = get_parallel_state().fsdp_mesh
    for sub in model.modules():
        if sub.__class__.__name__ in wrap_classes:
            fully_shard(sub, mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=True)
    _to_empty_preserving_nonpersistent_buffers(model, str(device))

    full_state = {}
    if dist.get_rank() == 0:
        full_state = model_cls.from_pretrained(path, dtype=dtype, device_map="cpu").state_dict()
    set_model_state_dict(
        model,
        full_state,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=True),
    )
    del full_state
    return model.eval()


def stack_hidden_states(output, layers: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    out = torch.stack([output.hidden_states[k] for k in layers], dim=1).to(dtype)
    b, n, seq_len, hidden = out.shape
    return out.permute(0, 2, 1, 3).reshape(b, seq_len, n * hidden)


@torch.no_grad()
def encode_qwen3_tokens(text_encoder, input_ids, attention_mask, layers, dtype) -> torch.Tensor:
    output = text_encoder(
        input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False
    )
    return stack_hidden_states(output, tuple(layers), dtype)


@torch.no_grad()
def encode_qwen3(text_encoder, tokenizer, prompts: List[str], max_len: int, layers, device, dtype) -> torch.Tensor:
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for p in prompts
    ]
    enc = tokenizer(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
    return encode_qwen3_tokens(
        text_encoder, enc["input_ids"].to(device), enc["attention_mask"].to(device), layers, dtype
    )


@torch.no_grad()
def encode_mistral3(text_encoder, processor, prompts: List[str], max_len: int, layers, device, dtype) -> torch.Tensor:
    """FLUX.2-dev text encoding, matching diffusers ``Flux2Pipeline._get_mistral_3_small_prompt_embeds``."""
    messages = [
        [
            {"role": "system", "content": [{"type": "text", "text": MISTRAL3_SYSTEM_MESSAGE}]},
            {"role": "user", "content": [{"type": "text", "text": p.replace("[IMG]", "")}]},
        ]
        for p in prompts
    ]
    enc = processor.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_len,
    )
    output = text_encoder(
        input_ids=enc["input_ids"].to(device),
        attention_mask=enc["attention_mask"].to(device),
        output_hidden_states=True,
        use_cache=False,
    )
    return stack_hidden_states(output, tuple(layers), dtype)


def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def inference_sigmas(image_grid_thw: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Per-sample shifted sigmas ``[B, N + 1]`` as used by diffusers ``Flux2Pipeline``."""
    batch_size = image_grid_thw.shape[0]
    device = image_grid_thw.device
    sigmas = torch.linspace(1.0, 1.0 / num_steps, num_steps, device=device, dtype=torch.float32)
    sigmas = torch.cat([sigmas, torch.zeros(1, device=device)]).unsqueeze(0).expand(batch_size, -1)
    seq_lens = image_grid_thw[:, -2:].prod(dim=-1)
    mus = torch.tensor([compute_empirical_mu(int(s), num_steps) for s in seq_lens.tolist()], device=device)
    alpha = torch.exp(mus).unsqueeze(1)
    return alpha * sigmas / (1.0 + (alpha - 1.0) * sigmas)


def unpatchify_latents(latents: torch.Tensor) -> torch.Tensor:
    """``(B, 4C, H/2, W/2)`` -> ``(B, C, H, W)``."""
    b, c4, h2, w2 = latents.shape
    c = c4 // 4
    latents = latents.reshape(b, c, 2, 2, h2, w2).permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c, h2 * 2, w2 * 2)


def flux2_vae_decode(vae, packed_latent: torch.Tensor, h: int, w: int, dtype: torch.dtype) -> torch.Tensor:
    """Decode one sample's packed ``(h * w, C)`` latent tokens with ``AutoencoderKLFlux2``."""
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dtype)
    latent = packed_latent.to(dtype).reshape(1, h, w, -1).permute(0, 3, 1, 2)
    latent = unpatchify_latents(latent * bn_std + bn_mean)
    return vae.decode(latent, return_dict=False)[0]


class Flux2TextEncoder:
    """Frozen, FSDP-sharded text encoder: Qwen3 for Klein models, Mistral3 for FLUX.2-dev."""

    def __init__(self, family: str, text_encoder_path: str, tokenizer_path: str, max_len: int, layers, device, dtype):
        self.family = family
        self.max_len = max_len
        self.layers = tuple(layers)
        self.device = device
        self.dtype = dtype
        if family == "flux2":
            self.model = load_sharded_text_encoder(
                Mistral3ForConditionalGeneration,
                text_encoder_path,
                dtype,
                ["MistralDecoderLayer", "PixtralAttentionLayer"],
                device,
            )
            self.processor = AutoProcessor.from_pretrained(tokenizer_path)
            self.tokenizer = None
        elif family == "klein":
            self.model = load_sharded_text_encoder(
                Qwen3ForCausalLM, text_encoder_path, dtype, ["Qwen3DecoderLayer"], device
            )
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            raise ValueError(f"Unknown text encoder family {family!r}, expected 'klein' or 'flux2'.")

    def encode(self, prompts: List[str]) -> torch.Tensor:
        if self.family == "flux2":
            embeds = encode_mistral3(
                self.model, self.processor, prompts, self.max_len, self.layers, self.device, self.dtype
            )
        else:
            embeds = encode_qwen3(
                self.model, self.tokenizer, prompts, self.max_len, self.layers, self.device, self.dtype
            )
        if embeds.shape[1] != self.max_len:
            raise ValueError(f"Encoded text length {embeds.shape[1]} != max_text_token_len {self.max_len}")
        return embeds

    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return encode_qwen3_tokens(self.model, input_ids, attention_mask, self.layers, self.dtype)
