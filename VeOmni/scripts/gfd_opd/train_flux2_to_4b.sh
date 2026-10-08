#!/bin/bash
# GFD-OPD: FLUX.2 32B or 9B -> Klein 4B.
#   bash scripts/gfd_opd/train_flux2_to_4b.sh 32b [extra --field value overrides]
#   bash scripts/gfd_opd/train_flux2_to_4b.sh 9b
set -e
cd "$(dirname "$0")/../.."

TEACHER=${1:-32b}
shift || true

bash train.sh tasks/gfd_opd/train_flux2.py configs/gfd_opd/flux2_${TEACHER}_to_4b.yaml "$@"
