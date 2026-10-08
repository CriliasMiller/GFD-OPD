from dataclasses import replace
from typing import Any, Dict, List, Optional

import torch
from torch.distributed._composable.fsdp import fully_shard

from veomni.arguments import GradientCheckpointingConfig, MixedPrecisionConfig, ModelArguments
from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.model_runtime import VeOmniModelRuntime


class StudentRuntime(VeOmniModelRuntime):
    """The trained diffusion transformer. Stores the step counter beside the weights for resume."""

    global_step: int = 0

    def _build_model_assets(self) -> None:
        self.model_assets = [self.model_config]

    def extra_state(self) -> Dict[str, Any]:
        return {"global_step": self.global_step}

    def load_extra_state(self, extra_state: Dict[str, Any]) -> None:
        self.global_step = int(extra_state.get("global_step", 0))


class FrozenModelRuntime(VeOmniModelRuntime):
    """A teacher or reference model: FSDP-sharded in bf16, no gradients, no optimizer, no checkpoint."""

    @property
    def skip_hf_weight_load(self) -> bool:
        return False

    def _freeze_model_module(self) -> None:
        self.model.requires_grad_(False)

    def _build_parallelized_model(self) -> None:
        super()._build_parallelized_model()
        self.model.eval()

    def _build_optimizer(self, param_groups=None) -> None:
        return

    def _build_model_assets(self) -> None:
        self.model_assets = []

    def build_checkpoint(self) -> None:
        return


class InferenceRuntime(FrozenModelRuntime):
    """A frozen model that can still restore a DCP step through ``load()``."""

    @property
    def skip_hf_weight_load(self) -> bool:
        return VeOmniModelRuntime.skip_hf_weight_load.fget(self)

    def build_checkpoint(self) -> None:
        VeOmniModelRuntime.build_checkpoint(self)


def frozen_model_args(model_path: str, student: ModelArguments, config_path: Optional[str] = None) -> ModelArguments:
    fsdp_config = replace(student.accelerator.fsdp_config, mixed_precision=MixedPrecisionConfig(enable=False))
    accelerator = replace(
        student.accelerator,
        fsdp_config=fsdp_config,
        gradient_checkpointing=GradientCheckpointingConfig(enable=False),
    )
    return ModelArguments(
        model_path=model_path,
        config_path=config_path,
        accelerator=accelerator,
        ops_implementation=student.ops_implementation,
        broadcast_model_weights_from_rank0=student.broadcast_model_weights_from_rank0,
    )


def shard_frozen_module(module: torch.nn.Module, wrap_classes: List[str]) -> torch.nn.Module:
    """FSDP2-shard an eagerly loaded frozen module (text encoders) so each rank holds 1/N of it."""
    module.requires_grad_(False)
    module.eval()
    mesh = get_parallel_state().fsdp_mesh
    for sub in module.modules():
        if sub.__class__.__name__ in wrap_classes:
            fully_shard(sub, mesh=mesh, reshard_after_forward=True)
    fully_shard(module, mesh=mesh, reshard_after_forward=True)
    return module
