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

The code lives in [`VeOmni/`](VeOmni) (a fork of [VeOmni](https://github.com/ByteDance-Seed/VeOmni)). All commands run from `VeOmni/`.

```shell
cd VeOmni
pip install -e .
pip install transformers==5.16.1 diffusers==0.37.0 flash-attn
```

Point the `model_path` / `vae_path` / text-encoder / tokenizer fields in `configs/gfd_opd/*.yaml` to the diffusers subfolders of the student, teacher(s) and reference model, and each teacher's `prompt_path` to a prompt file (`.txt`, one prompt per line, or `.jsonl` with a `prompt` key; we use the [Flow-GRPO](https://github.com/yifan123/flow_grpo) splits). The configs ship with the paper's hyper-parameters.

### Training

```shell
# SD3.5 Large experts -> SD3.5 Medium
bash train.sh tasks/gfd_opd/train_sd35.py configs/gfd_opd/sd35_large_to_medium.yaml

# FLUX.2-dev 32B -> FLUX.2 Klein 4B  /  FLUX.2 Klein 9B -> 4B
bash train.sh tasks/gfd_opd/train_flux2.py configs/gfd_opd/flux2_32b_to_4b.yaml
bash train.sh tasks/gfd_opd/train_flux2.py configs/gfd_opd/flux2_9b_to_4b.yaml
```

`train.sh` uses every GPU in `CUDA_VISIBLE_DEVICES`. Any config field can be overridden on the command line, e.g. `--opd.guided_cfg 4.5 --opd.lambda_val 1.25 --train.wandb.enable true`. Checkpoints go to `train.checkpoint.output_dir/checkpoints/global_step_N/`, and the final weights are also exported as safetensors under `hf_ckpt/`.

### Sampling

```shell
bash train.sh tasks/gfd_opd/infer_sd35.py configs/gfd_opd/infer_sd35.yaml \
    --infer.checkpoint_path output/gfd_opd_sd35_large_to_medium/checkpoints/global_step_1500 \
    --infer.prompt_path configs/gfd_opd/eval_prompts.txt \
    --infer.output_dir output/samples/sd35

bash train.sh tasks/gfd_opd/infer_flux2.py configs/gfd_opd/infer_flux2_4b.yaml \
    --infer.checkpoint_path output/gfd_opd_flux2_32b_to_4b/checkpoints/global_step_1500 \
    --infer.output_dir output/samples/flux2_4b
```

Distilled students are sampled at `infer.guidance_scale 2.0` (the default, as in the paper). To sample a base model leave `infer.checkpoint_path` unset and use its usual guidance (`4.5` for SD3.5, `4.0` for FLUX.2 Klein). Images are written to `infer.output_dir/cfg_<line>_<slug>/`.

## Roadmap

- [x] Training and sampling code (SD3.5 and FLUX.2)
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
