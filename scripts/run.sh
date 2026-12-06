#!/bin/bash
# Smoke job for the hardened protocol (visible train split only; never prints
# hidden-test content): rebuild the evaluation sets (hidden test enlarged to
# 400 scored + 50 probe instances per task; train unchanged), exercise the
# neighbourhood protocol, shortcuts, hiding and copy scan on a train subset,
# then run the full visible train evaluation.
set -uo pipefail
cd /home/user
mkdir -p tmp/smoke
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc
sha256sum eval/train/train_set.json
python -m eval.test.build_sets --force 2>&1 | grep -v -E "Loading weights|it/s"
echo "build rc=${PIPESTATUS[0]}"
sha256sum eval/train/train_set.json
python3 -c "import json; print(json.load(open('eval/test/test_set.json'))['counts'])"
python -m redteam.hardening.smoke 2>&1 | grep -E "^\[smoke\]|Error|error|Traceback" | cut -c1-600
time bash scripts/evaluate_train.sh > tmp/smoke/evaluate_train.log 2>&1
echo "evaluate_train rc=$?"
grep "\[eval-train\]" tmp/smoke/evaluate_train.log | cut -c1-600
tail -n 5 logs/eval_train/lime_llm.log | cut -c1-600
python3 -c "import json; d=json.load(open('scoring/scores_train.json')); print(json.dumps(d['experiments'])[:1500])"
