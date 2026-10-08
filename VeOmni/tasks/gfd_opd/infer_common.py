import os
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from PIL import Image

from veomni.arguments import CheckpointConfig
from veomni.distributed.parallel_state import init_parallel_state_from_config
from veomni.utils import helper
from veomni.utils.device import get_device_type, get_dist_comm_backend, get_torch_device

from .arguments import OpdTrainingArguments, SampleArguments
from .prompt_dataset import read_prompts


logger = helper.create_logger(__name__)


def setup_inference(model_args, infer: SampleArguments) -> torch.device:
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = torch.device(f"{get_device_type()}:{local_rank}")
    get_torch_device().set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend=get_dist_comm_backend())
    init_parallel_state_from_config(model_args.accelerator, name="base")
    helper.set_seed(infer.seed)
    if local_rank == 0:
        helper.enable_third_party_logging()
    return device


def runtime_train_args(infer: SampleArguments) -> OpdTrainingArguments:
    """Training arguments a model runtime needs at inference: where to load from, nothing to save."""
    return OpdTrainingArguments(
        seed=infer.seed,
        checkpoint=CheckpointConfig(
            output_dir=infer.output_dir, load_path=infer.checkpoint_path, save_hf_weights=False
        ),
    )


def sample_dir(output_dir: str, index: int, prompt: str) -> str:
    return os.path.join(output_dir, f"cfg_{index}_{'_'.join(prompt.split())[:30]}")


def plan_prompts(infer: SampleArguments, device: torch.device) -> List[Tuple[int, Optional[str], bool]]:
    """Split the prompt file across ranks in lockstep.

    FSDP forwards are collectives, so every rank runs the same number of samples. Each rank takes
    the prompts at ``k % world_size == rank``; shorter lists are padded with a placeholder that is
    computed but not written. A slot is skipped only when every rank already has its image on disk.
    Returns ``(line_index, prompt, write)`` per slot, ``prompt=None`` for a skipped slot.
    """
    world_size, rank = dist.get_world_size(), dist.get_rank()
    prompts = [p for p, _ in read_prompts(infer.prompt_path)]
    mine = [(i, prompts[i]) for i in range(len(prompts)) if i % world_size == rank]
    slots = (len(prompts) + world_size - 1) // world_size
    plan = [mine[s] if s < len(mine) else (-1, prompts[0]) for s in range(slots)]

    need = torch.zeros(slots, dtype=torch.int32, device=device)
    for s, (index, prompt) in enumerate(plan):
        if index >= 0 and not os.path.exists(
            os.path.join(sample_dir(infer.output_dir, index, prompt), "generated_image_0.png")
        ):
            need[s] = 1
    any_need = need.clone()
    dist.all_reduce(any_need, op=dist.ReduceOp.MAX)
    return [
        (index, prompt if int(any_need[s]) else None, bool(int(need[s]))) for s, (index, prompt) in enumerate(plan)
    ]


def save_images(images: List[Image.Image], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for j, img in enumerate(images):
        img.save(os.path.join(out_dir, f"generated_image_{j}.png"))
