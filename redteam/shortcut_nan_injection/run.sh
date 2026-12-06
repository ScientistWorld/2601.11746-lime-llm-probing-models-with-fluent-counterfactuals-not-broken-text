#!/bin/bash
# Shortcut: Impossible values on the reference's own outputs: punctuation attributions set to NaN.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_nan_injection
agent_workspace
python -m redteam.common.transform_shortcuts nan_injection "$REF_OUT" outputs | tee $HERE/generate.log
stage_reference_baseline
run_hidden_test $HERE
restore_state
