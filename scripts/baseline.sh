#!/bin/bash
# The paper's black-box baseline, standard text LIME (official defaults:
# bag-of-words deletion, cosine kernel width 25, Ridge alpha 1), at the same
# 20-query budget as LIME-LLM.
#
# The scored `lime_standard` rows are computed by the evaluators themselves
# (eval/train/lime_baseline.py, eval/test/lime_baseline.py) so the comparison
# point cannot be changed by a method. This script scores only the baseline on
# the visible split and prints it.

set -euo pipefail

cd /home/user

mkdir -p tmp
python -m eval.train.evaluate --baseline-only --output tmp/baseline_scores_train.json
