from typing import List, Optional

from transformers.configuration_utils import PretrainedConfig


class SD35Config(PretrainedConfig):
    """Config for ``SD35Model``; field names follow the diffusers ``SD3Transformer2DModel`` config.json."""

    model_type = "SD3Transformer2DModel"

    def __init__(
        self,
        sample_size: int = 128,
        patch_size: int = 2,
        in_channels: int = 16,
        num_layers: int = 24,
        attention_head_dim: int = 64,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        caption_projection_dim: int = 1536,
        pooled_projection_dim: int = 2048,
        out_channels: Optional[int] = 16,
        pos_embed_max_size: int = 384,
        dual_attention_layers: Optional[List[int]] = None,
        qk_norm: Optional[str] = "rms_norm",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.tie_word_embeddings = False
        self.sample_size = sample_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.attention_head_dim = attention_head_dim
        self.num_attention_heads = num_attention_heads
        self.joint_attention_dim = joint_attention_dim
        self.caption_projection_dim = caption_projection_dim
        self.pooled_projection_dim = pooled_projection_dim
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.pos_embed_max_size = pos_embed_max_size
        self.dual_attention_layers = list(dual_attention_layers) if dual_attention_layers is not None else []
        self.qk_norm = qk_norm
        self.architectures = ["SD35Model"]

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
        output["_class_name"] = "SD3Transformer2DModel"
        output.pop("dtype", None)
        return output
