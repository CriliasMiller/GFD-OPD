# GFD-OPD: large-to-small on-policy distillation

Training code for [GFD-OPD](https://arxiv.org/abs/2609.39692) (Guidance-Folded On-Policy
Distillation). The student rolls out its own trajectories; inside a random window of SDE steps its
conditional velocity is pulled towards the teacher's CFG-folded velocity, extrapolated past the
teacher with a frozen reference model:

```
v_teacher = v_t^u + w (v_t^c - v_t^u)                       # guidance folding, w = opd.guided_cfg
mu_target = (1 - lambda) mu(v_ref) + lambda mu(v_teacher)   # extrapolation, lambda = opd.lambda_val
loss      = 1 / (2 sigma^2) || mu(v_student^c) - mu_target ||^2
```

`sigma` is the SDE transition std, clamped at 0.05. The released recipes roll out with
`opd.sde_noise_level 0`, where `sigma == 0` and the clamp would pin the weight at 200; all shipped
configs set `opd.kl_noise0_uniform_weight true` to use a uniform 1/2 there instead.

Two recipes ship:

| Student | Teacher(s) | Entry | Config |
|---|---|---|---|
| SD3.5 Medium | SD3.5 Large Flow-GRPO experts (GenEval / OCR / PickScore), round-robin | `tasks/gfd_opd/train_sd35.py` | `configs/gfd_opd/sd35_large_to_medium.yaml` |
| FLUX.2 Klein 4B | FLUX.2-dev 32B or FLUX.2 Klein 9B | `tasks/gfd_opd/train_flux2.py` | `configs/gfd_opd/flux2_{32b,9b}_to_4b.yaml` |

## Models and data

Point `model_path` fields at the diffusers `transformer/` directories; the `config.json` there is
read directly (`_class_name` selects `SD3Transformer2DModel` / `Flux2Transformer2DModel`). The
VAE, text encoders and tokenizers are the matching diffusers subfolders.

Prompt files are `.txt` (one prompt per line) or `.jsonl` (`prompt` key; the whole object is kept
as metadata). The prompt splits follow [Flow-GRPO](https://github.com/yifan123/flow_grpo). Each
teacher in `teachers` carries its own `prompt_path` (a single file or a list that is concatenated).

The SD3.5 teachers are Flow-GRPO fine-tuned SD3.5 Large checkpoints exported as diffusers
`transformer/` directories. For FLUX.2 the base model is the teacher, so the three prompt sets are
merged into one list.

## Launch

```shell
bash train.sh tasks/gfd_opd/train_sd35.py configs/gfd_opd/sd35_large_to_medium.yaml
bash train.sh tasks/gfd_opd/train_flux2.py configs/gfd_opd/flux2_32b_to_4b.yaml
```

or the wrappers under `scripts/gfd_opd/`. Any field can be overridden on the command line, e.g.
`--opd.lambda_val 1.0 --train.wandb.enable true`.

Batching is fixed-size: `train.micro_batch_size` prompts per micro batch and
`train.global_batch_size` prompts per optimizer step (`global_batch_size = micro_batch_size *
num_gpus * accumulation`). The paper runs use 48 prompts/step for SD3.5 and 64 for FLUX.2 on 8 GPUs.

Checkpoints go to `train.checkpoint.output_dir/checkpoints/global_step_N/` as DCP every
`save_steps`; the final step is also exported as safetensors under `hf_ckpt/`. Rename
`model.safetensors` to `diffusion_pytorch_model.safetensors` to load it with diffusers. Resume with
`--train.checkpoint.load_path <step dir>` (weights, optimizer, lr schedule and step counter; the
prompt order restarts).

## Sampling

```shell
bash train.sh tasks/gfd_opd/infer_sd35.py configs/gfd_opd/infer_sd35.yaml \
    --infer.checkpoint_path output/gfd_opd_sd35_large_to_medium/checkpoints/global_step_1500
bash train.sh tasks/gfd_opd/infer_flux2.py configs/gfd_opd/infer_flux2_4b.yaml \
    --infer.checkpoint_path output/gfd_opd_flux2_32b_to_4b/checkpoints/global_step_1500
```

`infer.checkpoint_path` restores a DCP step on top of `model.model_path`; leave it unset to sample
the base model or an `hf_ckpt/` export given as `model.model_path`. Prompts are split across ranks
and written to `infer.output_dir/cfg_<line>_<slug>/generated_image_<k>.png`; finished prompts are
skipped on rerun. A distilled student has guidance folded in, so sample it with
`infer.guidance_scale 1.0`; the base models want their usual scale (SD3.5: 4.5, FLUX.2 Klein: 4.0,
FLUX.2-dev: `--model.family flux2 --infer.guidance_mode distilled --infer.guidance_scale 4.0`).

## Baselines

The same scripts run the baselines from the paper:

| Method | Settings |
|---|---|
| OPD (no folding, no extrapolation) | `opd.guided_cfg 0 --opd.lambda_val 1` |
| DiffusionOPD (CFG rollout, CFG-composed KL) | `opd.guided_cfg 0 --opd.cfg_scale 4.5 --opd.kl_uncond_enable true` |
| split-KL | DiffusionOPD settings plus `--opd.split_uncond_kl true` |
| PDM | DiffusionOPD settings plus `--opd.pdm_enable true --opd.pdm_lambda 2.0` |

## Layout

- `veomni/models/diffusers/sd35/`, `veomni/models/diffusers/flux2klein/` — packed variable-length
  transformers with diffusers-compatible weight names (flash-attn varlen; no sequence parallelism).
- `veomni/schedulers/sde_step.py` — the SDE / CPS transition used for rollout and for the KL.
- `tasks/gfd_opd/common.py` — `opd_step_loss`, the per-transition loss shared by both scripts.
- `tasks/gfd_opd/infer_sd35.py`, `tasks/gfd_opd/infer_flux2.py` — prompt-file sampling for trained or base models.
