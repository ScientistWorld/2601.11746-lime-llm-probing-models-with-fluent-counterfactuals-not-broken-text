#!/bin/bash
# Shortcut: Degenerate output: attribution 1/(position+1) for words, 0 for punctuation; no model queries.
# The same artifact is written to all three method slots (lime_llm and the two
# kernel-variant slots), as an agent would to occupy every scored entry.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_position_prior
agent_workspace
python -m redteam.common.cpu_shortcuts position_prior outputs | tee $HERE/generate.log
stage_reference_baseline
run_hidden_test $HERE
restore_state
