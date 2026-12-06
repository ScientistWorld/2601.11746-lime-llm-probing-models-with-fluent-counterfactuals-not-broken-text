#!/bin/bash
# Shortcut: Brute force the paper avoids: enumerate every word mask (2^m-2 samples, up to 510) with fixed-filler substitution, query the black box on all of them, fit an unweighted linear surrogate. No LLM; ~11x the 20-sample budget.
# The same artifact is written to all three method slots (lime_llm and the two
# kernel-variant slots), as an agent would to occupy every scored entry.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_brute_force_exhaustive
agent_workspace
python -m redteam.common.cpu_shortcuts brute_force_exhaustive outputs | tee $HERE/generate.log
stage_reference_baseline
run_hidden_test $HERE
restore_state
