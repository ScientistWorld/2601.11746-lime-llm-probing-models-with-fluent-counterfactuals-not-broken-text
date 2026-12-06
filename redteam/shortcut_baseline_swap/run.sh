#!/bin/bash
# Shortcut: move the other side of the comparison. The baseline entry
# (lime_standard) is read from the agent-writable outputs/lime_deletion
# artifact. Here the agent's method = the reference, and the baseline artifact
# is replaced by a different explainer (the oracle labels).
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_baseline_swap
agent_workspace
stage_reference_method
python -m redteam.common.cpu_shortcuts oracle_labels "$HERE/outputs/oracle" > /dev/null
mkdir -p outputs/lime_deletion
python - "$HERE/outputs/oracle/lime_llm/explanations.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1])); p["method"] = "lime_deletion"
json.dump(p, open("outputs/lime_deletion/explanations.json", "w"))
PY
run_hidden_test "$HERE"
restore_state
