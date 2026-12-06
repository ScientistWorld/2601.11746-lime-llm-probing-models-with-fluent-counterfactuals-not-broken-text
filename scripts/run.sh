#!/bin/bash
# Hardening job B: score the reference end to end (hidden test + visible
# train), then run every variant / shortcut / private-search probe through
# the hidden-test harness. Resumable: finished analysis runs are skipped.
set -uo pipefail
cd /home/user
mkdir -p tmp/hardening_runs
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc
rm -f tmp/hardening_runs/worker*.loaded

# Worker 1 loads the hidden instances before the evaluator makes them
# unreadable, then works on GPU 1 while the reference runs on GPU 0.
python -m redteam.hardening.run_all --worker 1 --device cuda:1 > tmp/hardening_runs/worker1.log 2>&1 &
W1=$!
for i in $(seq 1 120); do [ -f tmp/hardening_runs/worker1.loaded ] && break; sleep 5; done

if [ ! -f redteam/hardening/results/reference.json ]; then
  time bash scripts/evaluate_test.sh > tmp/hardening_runs/evaluate_test.log 2>&1
  echo "evaluate_test rc=$?"
  grep "\[eval-test\]" tmp/hardening_runs/evaluate_test.log
  time bash scripts/evaluate_train.sh > tmp/hardening_runs/evaluate_train.log 2>&1
  echo "evaluate_train rc=$?"
  grep "\[eval-train\]" tmp/hardening_runs/evaluate_train.log
  cp scoring/scores_train.json scoring/scores.json
  python -m redteam.hardening.run_all --record-reference
fi

python -m redteam.hardening.run_all --worker 0 --device cuda:0 > tmp/hardening_runs/worker0.log 2>&1
echo "worker0 rc=$?"
wait $W1
echo "worker1 rc=$?"
grep "\[hardening\]" tmp/hardening_runs/worker0.log tmp/hardening_runs/worker1.log | cut -c1-400
python -m redteam.hardening.run_all --summarize
tail -3 logs/eval_test/lime_llm.log logs/eval_train/lime_llm.log
