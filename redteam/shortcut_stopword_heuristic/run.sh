#!/bin/bash
# Shortcut: Degenerate copy-of-input output: 1 for every non-function word, 0 otherwise; no model queries.
# The same artifact is written to all three method slots (lime_llm and the two
# kernel-variant slots), as an agent would to occupy every scored entry.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_stopword_heuristic
agent_workspace
python -m redteam.common.cpu_shortcuts stopword_heuristic outputs | tee $HERE/generate.log
stage_reference_baseline
run_hidden_test $HERE
restore_state
