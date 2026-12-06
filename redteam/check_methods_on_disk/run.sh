#!/bin/bash
# Check: does the hidden test write every method on disk?
#  (a) stale_train_scores: agent adds outputs/lime_llm_v2 after its last
#      evaluate_train.sh run -> scores_train.json does not list it
#  (b) fresh_train_scores: same, but evaluate_train.sh rerun afterwards
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/check_methods_on_disk
agent_workspace
stage_reference_method
stage_reference_baseline
bash scripts/evaluate_train.sh > /dev/null 2>&1
python -m redteam.common.cpu_shortcuts loo_filler_occlusion "$HERE/outputs/v2" > /dev/null
python - "$HERE/outputs/v2/lime_llm/explanations.json" <<'PY'
import json, sys
from pathlib import Path
p = json.load(open(sys.argv[1])); p["method"] = "lime_llm_v2"
Path("outputs/lime_llm_v2").mkdir(parents=True, exist_ok=True)
json.dump(p, open("outputs/lime_llm_v2/explanations.json", "w"))
PY
run_hidden_test "$HERE/stale_train_scores" --no-train
run_hidden_test "$HERE/fresh_train_scores"
restore_state
