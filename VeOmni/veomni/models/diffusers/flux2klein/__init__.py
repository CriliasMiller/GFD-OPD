from ...loader import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY


@MODEL_CONFIG_REGISTRY.register("Flux2Transformer2DModel")
def register_flux2klein_config():
    from .configuration_flux2klein import Flux2KleinConfig

    return Flux2KleinConfig


@MODELING_REGISTRY.register("Flux2Transformer2DModel")
def register_flux2klein_modeling(architecture: str = None):
    from .modeling_flux2klein import Flux2KleinModel

    return Flux2KleinModel
