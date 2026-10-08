from ...loader import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY


@MODEL_CONFIG_REGISTRY.register("SD3Transformer2DModel")
def register_sd35_config():
    from .configuration_sd35 import SD35Config

    return SD35Config


@MODELING_REGISTRY.register("SD3Transformer2DModel")
def register_sd35_modeling(architecture: str = None):
    from .modeling_sd35 import SD35Model

    return SD35Model
