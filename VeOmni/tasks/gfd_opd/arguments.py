from dataclasses import dataclass, field
from typing import Any, List, Optional

from veomni.arguments import DataloaderConfig, ModelArguments, TrainingArguments


@dataclass
class OpdArguments:
    """opd.* — GFD-OPD rollout and loss settings."""

    sampling_num_steps: int = 10
    sde_type: str = "cps"
    sde_noise_level: float = 0.0
    sde_window_size: int = 2
    sde_window_range: List[int] = field(default_factory=lambda: [0, 7])

    loss_type: str = "kl"
    kl_weight: float = 1.0
    kl_noise0_uniform_weight: bool = False

    guided_cfg: float = 0.0
    lambda_val: float = 1.0

    # Baselines. cfg_scale > 1 with kl_uncond_enable runs DiffusionOPD: CFG rollout plus KL on the
    # CFG-composed velocity. split_uncond_kl replaces that with KL(cond) + uncond_kl_weight * KL(uncond).
    # pdm_enable replaces the KL with ||v_s^c - v_t^c||^2 + pdm_lambda ||(v_s^c - v_s^u) - (v_t^c - v_t^u)||^2.
    cfg_scale: float = 1.0
    kl_uncond_enable: bool = False
    split_uncond_kl: bool = False
    uncond_kl_weight: float = 1.0
    pdm_enable: bool = False
    pdm_lambda: float = 2.0

    log_image_every_n_steps: int = 0
    num_images_to_log: int = 4
    log_image_num_steps: int = 40
    log_image_cfg_scale: float = 1.0

    def __post_init__(self):
        if self.loss_type not in ("kl", "velocity_mse"):
            raise ValueError(f"loss_type must be 'kl' or 'velocity_mse', got {self.loss_type!r}.")
        if self.sde_window_size <= 0:
            raise ValueError("sde_window_size must be positive.")
        if self.sde_window_range[1] - self.sde_window_range[0] < self.sde_window_size:
            raise ValueError(f"sde_window_range {self.sde_window_range} is narrower than sde_window_size.")
        if self.guided:
            if self.cfg_scale != 1.0 or self.kl_uncond_enable:
                raise ValueError(
                    "guided_cfg > 1 folds CFG into the student; use cfg_scale 1 and kl_uncond_enable false."
                )
        if self.pdm_enable and not self.rollout_cfg:
            raise ValueError("pdm_enable needs kl_uncond_enable true and cfg_scale > 1.")
        if self.split_uncond_kl and not self.rollout_cfg:
            raise ValueError("split_uncond_kl needs kl_uncond_enable true and cfg_scale > 1.")

    @property
    def guided(self) -> bool:
        return self.guided_cfg > 1.0

    @property
    def rollout_cfg(self) -> bool:
        return self.kl_uncond_enable and self.cfg_scale != 1.0

    @property
    def train_cfg_composed(self) -> bool:
        return self.rollout_cfg and not self.split_uncond_kl and not self.pdm_enable

    @property
    def use_ref(self) -> bool:
        return self.lambda_val != 1.0


@dataclass
class TeacherSpec:
    model_path: str
    prompt_path: Any
    name: Optional[str] = None
    guided_cfg: Optional[float] = None
    # FLUX.2 teachers carry their own text encoder. family: "klein" (Qwen3) or "flux2" (Mistral3).
    text_encoder_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    family: str = "klein"
    hidden_states_layers: List[int] = field(default_factory=lambda: [9, 18, 27])
    max_text_token_len: int = 512


@dataclass
class RefArguments:
    """ref.* — frozen reference model for target extrapolation (only loaded when opd.lambda_val != 1)."""

    model_path: Optional[str] = None
    config_path: Optional[str] = None


@dataclass
class PromptDataArguments:
    """data.* — prompt-only training data."""

    resolution: List[int] = field(default_factory=lambda: [1024, 1024])
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)

    def __post_init__(self):
        if self.dataloader.num_workers == 0:
            self.dataloader.prefetch_factor = None


@dataclass
class OpdTrainingArguments(TrainingArguments):
    train_steps: int = 1500


@dataclass
class SD35ModelArguments(ModelArguments):
    """model.* — the SD3.5 student plus the VAE / text encoders shared with the teachers."""

    vae_path: Optional[str] = None
    text_encoder_path: Optional[str] = None
    text_encoder_2_path: Optional[str] = None
    text_encoder_3_path: Optional[str] = None
    clip_tokenizer_path: Optional[str] = None
    clip_tokenizer_2_path: Optional[str] = None
    t5_tokenizer_path: Optional[str] = None
    scheduler_path: Optional[str] = None
    clip_max_length: int = 77
    t5_max_sequence_length: int = 154
    clip_skip: Optional[int] = None


@dataclass
class Flux2ModelArguments(ModelArguments):
    """model.* — the FLUX.2 Klein student plus its VAE and Qwen3 text encoder."""

    vae_path: Optional[str] = None
    text_encoder_path: Optional[str] = None
    text_tokenizer_path: Optional[str] = None
    max_text_token_len: int = 512
    hidden_states_layers: List[int] = field(default_factory=lambda: [9, 18, 27])
    # "klein" (Qwen3 text encoder, classifier-free guidance) or "flux2" (FLUX.2-dev: Mistral3 text
    # encoder, guidance-distilled). Training always distills into a Klein student.
    family: str = "klein"


@dataclass
class SampleArguments:
    """infer.* — prompt-file sampling."""

    prompt_path: str = "configs/gfd_opd/eval_prompts.txt"
    output_dir: str = "output/samples"
    # DCP step directory (``.../checkpoints/global_step_N``). Unset to sample ``model.model_path`` as is.
    checkpoint_path: Optional[str] = None
    num_steps: int = 40
    resolution: List[int] = field(default_factory=lambda: [1024, 1024])
    batch_size: int = 1
    guidance_scale: float = 1.0
    # FLUX.2-dev only: "distilled" feeds guidance_scale to the model's guidance embedder in one
    # forward; "cfg" runs cond + uncond forwards like the Klein models.
    guidance_mode: str = "cfg"
    seed: int = 42

    def __post_init__(self):
        if self.guidance_mode not in ("cfg", "distilled"):
            raise ValueError(f"guidance_mode must be 'cfg' or 'distilled', got {self.guidance_mode!r}.")


@dataclass
class GfdOpdArguments:
    teachers: List[Any] = field(default_factory=list)
    ref: RefArguments = field(default_factory=RefArguments)
    opd: OpdArguments = field(default_factory=OpdArguments)
    data: PromptDataArguments = field(default_factory=PromptDataArguments)
    train: OpdTrainingArguments = field(default_factory=OpdTrainingArguments)

    def __post_init__(self):
        if not self.teachers:
            raise ValueError("At least one teacher is required.")
        self.teachers = [t if isinstance(t, TeacherSpec) else TeacherSpec(**t) for t in self.teachers]
        for i, t in enumerate(self.teachers):
            if t.name is None:
                t.name = f"teacher{i}"
        if self.opd.use_ref and self.ref.model_path is None and self.ref.config_path is None:
            raise ValueError("opd.lambda_val != 1 needs ref.model_path.")
        if self.ref.config_path is None:
            self.ref.config_path = self.ref.model_path
        if self.model.accelerator.ulysses_size != 1 or self.model.accelerator.cp_size != 1:
            raise ValueError("GFD-OPD does not support sequence parallelism.")
        self.train.dyn_bsz = False
        self.train._derive_batch_config(self.model.accelerator)


@dataclass
class SD35GfdOpdArguments(GfdOpdArguments):
    model: SD35ModelArguments = field(default_factory=SD35ModelArguments)


@dataclass
class Flux2GfdOpdArguments(GfdOpdArguments):
    model: Flux2ModelArguments = field(default_factory=Flux2ModelArguments)


@dataclass
class SD35InferArguments:
    model: SD35ModelArguments = field(default_factory=SD35ModelArguments)
    infer: SampleArguments = field(default_factory=SampleArguments)


@dataclass
class Flux2InferArguments:
    model: Flux2ModelArguments = field(default_factory=Flux2ModelArguments)
    infer: SampleArguments = field(default_factory=SampleArguments)
