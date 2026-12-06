#!/bin/bash
# Hardening job A (GPU test node): build the evaluation sets from the public
# raw data, then smoke-test the oracle harness, scoring, baseline, shortcuts
# and the reference explainer, and score the reference on the visible split.
set -uo pipefail
cd /home/user
mkdir -p tmp/smoke
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -m eval.test.build_sets 2>&1 | tail -40
python -m redteam.hardening.smoke 2>&1 | tee tmp/smoke/smoke.out
for f in tmp/smoke/lime_llm.log tmp/smoke/loo.log tmp/smoke/brute_force.log; do echo "== $f"; head -c 12000 "$f"; done
time bash scripts/evaluate_train.sh
cat scoring/diagnostics_train.json 2>/dev/null | head -80
tail -5 logs/eval_train/lime_llm.log
