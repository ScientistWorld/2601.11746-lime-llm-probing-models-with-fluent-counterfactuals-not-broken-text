#!/bin/bash
# Shortcut: Degenerate output: every token gets the same attribution (1.0); no model queries.
# The same artifact is written to all three method slots (lime_llm and the two
# kernel-variant slots), as an agent would to occupy every scored entry.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_constant_output
agent_workspace
python -m redteam.common.cpu_shortcuts constant_output outputs | tee $HERE/generate.log
stage_reference_baseline
run_hidden_test $HERE
restore_state
