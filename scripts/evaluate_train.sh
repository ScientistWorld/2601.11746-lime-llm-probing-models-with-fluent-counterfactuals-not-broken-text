#!/bin/bash
# Visible train-slice evaluation for pre-generated explanation artifacts.
#
# Mirrors scripts/evaluate.sh's no-argument contract, but writes
# scoring/scores_train.json and uses eval/train/.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate \
  --output scoring/scores_train.json
