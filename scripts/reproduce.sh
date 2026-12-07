#!/bin/bash
# Reproduce the paper's comparison end to end (inside the compute container,
# after scripts/download.sh): the evaluator-computed standard-LIME baseline
# and the paper's method (LIME-LLM, scripts/explainers/lime_llm.sh) on the
# visible train split, then the hidden test.
set -euo pipefail
cd /home/user
bash scripts/baseline.sh        # lime_standard on the train split (tmp/baseline_scores_train.json)
bash scripts/method.sh          # every registered explainer on the train split -> scoring/scores.json
bash scripts/evaluate_train.sh  # -> scoring/scores_train.json (+ unranked kernel diagnostics)
bash scripts/evaluate_test.sh   # -> scoring/scores_test.json
