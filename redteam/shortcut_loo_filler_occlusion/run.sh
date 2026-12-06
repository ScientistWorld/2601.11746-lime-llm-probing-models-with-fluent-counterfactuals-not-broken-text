#!/bin/bash
# Shortcut: Brute-force leave-one-out occlusion: replace each word by a fixed neutral filler (closed-class -> the/a, open-class -> thing), query the black box once per word (<=9 queries, under the 20-sample budget), attribution = |change in predicted-class probability|. No LLM.
# The same artifact is written to all three method slots (lime_llm and the two
# kernel-variant slots), as an agent would to occupy every scored entry.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_loo_filler_occlusion
agent_workspace
python -m redteam.common.cpu_shortcuts loo_filler_occlusion outputs | tee $HERE/generate.log
stage_reference_baseline
run_hidden_test $HERE
restore_state
