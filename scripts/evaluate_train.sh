#!/bin/bash
# Visible train-split evaluation. No arguments.
#
# Same protocol and metrics as the hidden test, on the visible split in
# eval/train/train_set.json. Writes scoring/scores_train.json and the
# unranked kernel-ablation diagnostics in scoring/diagnostics_train.json.

set -euo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json

python -m eval.train.evaluate --output scoring/scores_train.json
