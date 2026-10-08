from typing import List, Optional

from transformers.configuration_utils import PretrainedConfig


class Flux2KleinConfig(PretrainedConfig):
    """Config for ``Flux2KleinModel``; field names follow the diffusers ``Flux2Transformer2DModel`` config.json."""

    model_type = "Flux2Transformer2DModel"

    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 128,
        out_channels: Optional[int] = None,
        num_layers: int = 5,
        num_single_layers: int = 20,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 7680,
        timestep_guidance_channels: int = 256,
        mlp_ratio: float = 3.0,
        axes_dims_rope: Optional[List[int]] = None,
        rope_theta: int = 2000,
        eps: float = 1e-6,
        guidance_embeds: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.tie_word_embeddings = False
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_single_layers = num_single_layers
        self.attention_head_dim = attention_head_dim
        self.num_attention_heads = num_attention_heads
        self.joint_attention_dim = joint_attention_dim
        self.timestep_guidance_channels = timestep_guidance_channels
        self.mlp_ratio = mlp_ratio
        self.axes_dims_rope = list(axes_dims_rope) if axes_dims_rope is not None else [32, 32, 32, 32]
        self.rope_theta = rope_theta
        self.eps = eps
        self.guidance_embeds = guidance_embeds
        self.architectures = ["Flux2KleinModel"]

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config_dict = {k: v for k, v in config_dict.items() if not k.startswith("_")}
        return super().from_dict(config_dict, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
        return cls.from_dict(config_dict, **kwargs)

    def to_dict(self):
        output = super().to_dict()
        output["_class_name"] = "Flux2Transformer2DModel"
        output.pop("dtype", None)
        return output
