import json
import os
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from veomni.data.data_collator import DataCollator


def read_prompts(path: Union[str, Sequence[str]]) -> List[Tuple[str, Dict[str, Any]]]:
    """Read ``.txt`` (one prompt per line) or ``.jsonl`` (``prompt`` / ``caption`` / ``text`` key) files.

    The parsed jsonl object is kept as per-prompt metadata (e.g. GenEval's ``{tag, include, exclude}``).
    """
    paths = [path] if isinstance(path, str) else list(path)
    samples = []
    for p in paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Prompt file not found: {p}")
        ext = os.path.splitext(p)[-1].lower()
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if ext == ".txt":
                    samples.append((line, {}))
                elif ext == ".jsonl":
                    obj = json.loads(line)
                    prompt = obj.get("prompt") or obj.get("caption") or obj.get("text")
                    if prompt:
                        samples.append((prompt, obj))
                else:
                    raise ValueError(f"Unsupported prompt file {p}; use .txt or .jsonl")
    if not samples:
        raise ValueError(f"No prompts loaded from {paths}")
    return samples


class PromptDataset(Dataset):
    """Prompts at a fixed latent grid. Items are wrapped in a list to match the fixed-batch dataloader contract."""

    def __init__(
        self,
        samples: List[Tuple[str, Dict[str, Any]]],
        latent_hw: Tuple[int, int],
        tokenize: Optional[Callable[[str], Dict[str, torch.Tensor]]] = None,
        shuffle_seed: Optional[int] = None,
    ):
        self.samples = list(samples)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(self.samples)
        self.latent_hw = latent_hw
        self.tokenize = tokenize

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> List[Dict[str, Any]]:
        prompt, metadata = self.samples[idx]
        item = {
            "prompt": prompt,
            "metadata": metadata,
            "image_grid_thw": torch.tensor([1, *self.latent_hw], dtype=torch.long),
        }
        if self.tokenize is not None:
            item.update(self.tokenize(prompt))
        return [item]


@dataclass
class PromptCollator(DataCollator):
    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {
            "prompt": [f["prompt"] for f in features],
            "metadata": [f["metadata"] for f in features],
            "image_grid_thw": torch.stack([f["image_grid_thw"] for f in features]),
        }
        for key in ("txt_input_ids", "txt_attention_mask"):
            if key in features[0]:
                batch[key] = torch.stack([f[key] for f in features])
        return batch


def qwen3_tokenizer_fn(tokenizer, max_len: int) -> Callable[[str], Dict[str, torch.Tensor]]:
    """Chat-template tokenization matching diffusers' ``Flux2KleinPipeline``."""

    def tokenize(prompt: str) -> Dict[str, torch.Tensor]:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
        return {"txt_input_ids": enc["input_ids"][0], "txt_attention_mask": enc["attention_mask"][0]}

    return tokenize
