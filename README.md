# GFD-OPD: Guidance-Folded On-Policy Distillation of Diffusion Models Across Scales

[![arXiv](https://img.shields.io/badge/arXiv-2609.39692-b31b1b.svg)](https://arxiv.org/abs/2609.39692)

Official implementation of **GFD-OPD**, a simple recipe for **large-to-small on-policy distillation of diffusion models** (e.g. SD3.5-Large → SD3.5-Medium, FLUX.2-32B → FLUX.2-4B).

> 🚧 **Training and sampling code is released** (see [Getting Started](#getting-started)). Distilled checkpoints and evaluation scripts are coming soon. Star / watch the repo to get notified.

<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

## Overview

Standard diffusion OPD breaks down when the student is smaller than the teacher: the student cannot fully match the teacher, and classifier-free guidance amplifies the remaining mismatch at sampling time, producing visible artifacts.

<p align="center">
  <img src="assets/artifacts.png" width="100%">
</p>

*Prior large-to-small recipes (DiffusionOPD, PDM, split-KL) produce haze, desaturation and corrupted textures when distilling SD3.5-Large into SD3.5-Medium; GFD-OPD does not.*

GFD-OPD fixes this by training the student's single conditional branch on the teacher's **CFG-folded velocity** (so there is nothing left for guidance to amplify) and **extrapolating the target beyond the teacher** to push the student further.

<p align="center">
  <img src="assets/overview.png" width="100%">
</p>

**Results.** Distilling SD3.5-Large into SD3.5-Medium, GFD-OPD removes the artifacts of prior recipes, ranks first on all seven metrics (task rewards and image quality), surpasses the large teacher on GenEval and OCR, and overtakes all baselines within ~10 GPU-hours. The same holds for FLUX.2-9B / 32B → 4B.

## Qualitative Results

**SD3.5-Large → SD3.5-Medium**

<p align="center">
  <img src="assets/quality_sd35.png" width="100%">
</p>

**FLUX.2-9B / 32B → FLUX.2-4B**

<p align="center">
  <img src="assets/quality_flux.png" width="100%">
</p>

## Getting Started

The code lives in [`VeOmni/`](VeOmni) (a fork of [VeOmni](https://github.com/ByteDance-Seed/VeOmni)); the full walkthrough is in [VeOmni/docs/examples/gfd_opd.md](VeOmni/docs/examples/gfd_opd.md). All commands below run from `VeOmni/`.

### Installation

```shell
cd VeOmni
pip install -e .
pip install transformers==5.16.1 diffusers==0.37.0 flash-attn
```

### Models and prompts

Set the `model_path` / `vae_path` / text-encoder / tokenizer fields in `configs/gfd_opd/*.yaml` to the diffusers subfolders of the student and teacher(s):

| Recipe | Student | Teacher(s) | Reference |
|---|---|---|---|
| `sd35_large_to_medium.yaml` | SD3.5 Medium | SD3.5 Large Flow-GRPO experts (GenEval / OCR / PickScore), round-robin | SD3.5 Medium base |
| `flux2_32b_to_4b.yaml` | FLUX.2 Klein 4B | FLUX.2-dev 32B | FLUX.2 Klein 4B base |
| `flux2_9b_to_4b.yaml` | FLUX.2 Klein 4B | FLUX.2 Klein 9B | FLUX.2 Klein 4B base |

Each teacher entry carries its own `prompt_path` (`.txt`, one prompt per line, or `.jsonl` with a `prompt` key). The prompt splits follow [Flow-GRPO](https://github.com/yifan123/flow_grpo).

### Training

```shell
# SD3.5 Large experts -> SD3.5 Medium (8 GPUs, 48 prompts/step, 1500 steps)
bash scripts/gfd_opd/train_sd35_large_to_medium.sh

# FLUX.2-dev 32B -> FLUX.2 Klein 4B / FLUX.2 Klein 9B -> 4B (8 GPUs, 64 prompts/step, 1500 steps)
bash scripts/gfd_opd/train_flux2_to_4b.sh 32b
bash scripts/gfd_opd/train_flux2_to_4b.sh 9b
```

The wrappers call `bash train.sh <task> <config>`; `train.sh` picks up every visible GPU (`CUDA_VISIBLE_DEVICES`) and `NNODES` for multi-node. Any config field can be overridden on the command line:

```shell
bash scripts/gfd_opd/train_sd35_large_to_medium.sh \
    --opd.guided_cfg 4.5 --opd.lambda_val 1.25 \
    --train.lr 5e-6 --train.train_steps 1500 \
    --train.checkpoint.output_dir output/gfd_opd_sd35_large_to_medium \
    --train.wandb.enable true
```

The shipped configs are the paper recipe: cond-only rollout with the CPS sampler at `sde_noise_level 0`, 10 sampling steps, a 2-step KL window drawn from steps `[0, 7]`, guidance folding `w = 4.5` (SD3.5) / `4.0` (FLUX.2), extrapolation `λ = 1.25` (SD3.5) / `1.4` (FLUX.2), and a uniform KL weight of 1/2 (`opd.kl_noise0_uniform_weight true`). Checkpoints are written to `train.checkpoint.output_dir/checkpoints/global_step_N/` (DCP) every `save_steps`; the final step is also exported as safetensors under `hf_ckpt/`. The baselines from the paper (OPD, DiffusionOPD, split-KL, PDM) run from the same scripts with the overrides listed in the [docs](VeOmni/docs/examples/gfd_opd.md#baselines).

### Sampling

```shell
# distilled SD3.5 Medium student (guidance is folded in -> guidance_scale 1.0)
bash train.sh tasks/gfd_opd/infer_sd35.py configs/gfd_opd/infer_sd35.yaml \
    --infer.checkpoint_path output/gfd_opd_sd35_large_to_medium/checkpoints/global_step_1500 \
    --infer.prompt_path configs/gfd_opd/eval_prompts.txt \
    --infer.output_dir output/samples/sd35

# distilled FLUX.2 Klein 4B student
bash train.sh tasks/gfd_opd/infer_flux2.py configs/gfd_opd/infer_flux2_4b.yaml \
    --infer.checkpoint_path output/gfd_opd_flux2_32b_to_4b/checkpoints/global_step_1500 \
    --infer.output_dir output/samples/flux2_4b
```

`infer.checkpoint_path` restores a DCP step on top of `model.model_path`; leave it unset to sample the base model (or point `model.model_path` at an `hf_ckpt/` export). Useful overrides: `--infer.num_steps 40`, `--infer.resolution '[1024,1024]'`, `--infer.batch_size 1`, `--infer.seed 42`. To sample a base model for comparison use its usual guidance: `--infer.guidance_scale 4.5` for SD3.5, `4.0` for FLUX.2 Klein, and `--model.family flux2 --infer.guidance_mode distilled --infer.guidance_scale 4.0` for FLUX.2-dev. Prompts are split across the visible GPUs and written to `infer.output_dir/cfg_<line>_<slug>/generated_image_<k>.png`; finished prompts are skipped on rerun.

## Roadmap

- [x] Training code (SD3.5 and FLUX.2) — see [VeOmni/docs/examples/gfd_opd.md](VeOmni/docs/examples/gfd_opd.md)
- [ ] Distilled student checkpoints
- [ ] Evaluation scripts

## Citation

```bibtex
@misc{zhang2026gfdopdguidancefoldedonpolicydistillation,
      title={GFD-OPD: Guidance-Folded On-Policy Distillation of Diffusion Models Across Scales}, 
      author={Zhenxing Zhang and Jiayan Teng and Wenxu Wu and Zhuoyi Yang and Jiazheng Xu and Wendi Zheng and Jie Tang and Dan Guo and Meng Wang},
      year={2026},
      eprint={2609.39692},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.39692}, 
}
```

## Acknowledgements

Our codebase is built on [VeOmni](https://github.com/ByteDance-Seed/VeOmni). The reward suite and prompt splits follow [Flow-GRPO](https://github.com/yifan123/flow_grpo).
