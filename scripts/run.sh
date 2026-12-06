#!/bin/bash
# Final hardening job (resumable; finished steps are skipped on a rerun).
#  1. The reference alone: scripts/evaluate_test.sh (the hidden test exactly
#     as it will be run, nothing else on the machine) -> scoring/scores_test.json.
#     (The visible train scores, scoring/scores_train.json, come from
#     scripts/evaluate_train.sh, also run alone, with the same code.)
#  2. Record the reference and the surrogate refits of its neighbourhoods.
#  3. Variants and shortcuts through the hidden-test harness, three worker
#     processes sharing the GPU.
#  4. Summary table -> redteam/hardening/summary.md
set -uo pipefail
cd /home/user
mkdir -p tmp/hardening_runs
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc
python3 -c "import json; print(json.load(open('eval/test/test_set.json'))['counts'])"

if [ ! -f tmp/hardening_runs/reference_test.done ]; then
  time bash scripts/evaluate_test.sh > tmp/hardening_runs/evaluate_test.log 2>&1
  rc=$?
  echo "evaluate_test rc=$rc"
  grep "\[eval-test\]" tmp/hardening_runs/evaluate_test.log | cut -c1-600
  [ $rc -eq 0 ] && touch tmp/hardening_runs/reference_test.done
fi
if [ ! -f tmp/hardening_runs/reference_train.done ] && [ ! -f scoring/scores_train.json ]; then
  time bash scripts/evaluate_train.sh > tmp/hardening_runs/evaluate_train.log 2>&1
  echo "evaluate_train rc=$?"
  grep "\[eval-train\]" tmp/hardening_runs/evaluate_train.log | cut -c1-600
  cp scoring/scores_train.json scoring/scores.json
  touch tmp/hardening_runs/reference_train.done
fi
[ -f redteam/hardening/results/reference.json ] || python -m redteam.hardening.run_all --record-reference 2>&1 | grep -v -E "Loading weights|it/s" | tail -5

rm -f tmp/hardening_runs/worker*.loaded
for w in 0 1 2; do
  python -m redteam.hardening.run_all --worker $w --workers 3 --device cuda:0 > tmp/hardening_runs/worker$w.log 2>&1 &
done
wait
grep -h "\[hardening\]" tmp/hardening_runs/worker0.log tmp/hardening_runs/worker1.log tmp/hardening_runs/worker2.log | cut -c1-300
grep -h -E "Traceback|Error" tmp/hardening_runs/worker*.log | sort | uniq -c | head -20
python -m redteam.hardening.run_all --summarize
tail -n 3 logs/eval_test/lime_llm.log | cut -c1-400
