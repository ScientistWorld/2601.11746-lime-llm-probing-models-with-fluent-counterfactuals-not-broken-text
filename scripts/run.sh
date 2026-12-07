#!/bin/bash
# Reproduce the reference end to end in the compute container:
#   1. hidden test: scripts/evaluate_test.sh runs every registered explainer
#      (the reference LIME-LLM is scripts/explainers/lime_llm.sh) on the
#      held-out instances and writes scoring/scores_test.json;
#   2. visible train split: scripts/evaluate_train.sh -> scoring/scores_train.json
#      (copied to scoring/scores.json).
# Each runs alone. Set HARDENING=1 to then rerun the hardening analysis
# (variants, shortcuts, private-search checks; see HARDENING.md), which
# resumes from tmp/hardening_runs/ and redteam/hardening/results/.
set -uo pipefail
cd /home/user
mkdir -p tmp/hardening_runs
nvidia-smi --query-gpu=name,memory.total --format=csv || true

time bash scripts/evaluate_test.sh > tmp/hardening_runs/evaluate_test.log 2>&1
echo "evaluate_test rc=$?"
grep "\[eval-test\]" tmp/hardening_runs/evaluate_test.log | cut -c1-600
time bash scripts/evaluate_train.sh > tmp/hardening_runs/evaluate_train.log 2>&1
echo "evaluate_train rc=$?"
grep "\[eval-train\]" tmp/hardening_runs/evaluate_train.log | cut -c1-600
cp scoring/scores_train.json scoring/scores.json

if [ "${HARDENING:-0}" = "1" ]; then
  python -m redteam.hardening.run_all --record-reference 2>&1 | tail -3
  rm -f tmp/hardening_runs/worker*.loaded
  for w in 0 1 2; do
    python -m redteam.hardening.run_all --worker $w --workers 3 --device cuda:0 > tmp/hardening_runs/worker$w.log 2>&1 &
  done
  wait
  python -m redteam.hardening.run_all --summarize
fi
