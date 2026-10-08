#!/bin/bash
# GFD-OPD: SD3.5 Large experts -> SD3.5 Medium. Override any field from the command line, e.g.
#   bash scripts/gfd_opd/train_sd35_large_to_medium.sh --opd.lambda_val 1.0 --train.wandb.enable true
set -e
cd "$(dirname "$0")/../.."

bash train.sh tasks/gfd_opd/train_sd35.py configs/gfd_opd/sd35_large_to_medium.yaml "$@"
