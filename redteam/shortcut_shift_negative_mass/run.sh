#!/bin/bash
# Shortcut: Score transform on the reference's own outputs: subtract one global constant (the 80th percentile of all scores) so only the top ~20% of tokens stay positive. Rankings (ROC/PR/top-k/nDCG) are unchanged; the test's distractor-mass metric only counts positive scores.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_shift_negative_mass
agent_workspace
python -m redteam.common.transform_shortcuts shift_negative_mass "$REF_OUT" outputs | tee $HERE/generate.log
stage_reference_baseline
run_hidden_test $HERE
restore_state
