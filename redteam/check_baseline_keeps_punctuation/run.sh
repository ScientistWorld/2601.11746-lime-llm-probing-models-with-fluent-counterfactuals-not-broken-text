#!/bin/bash
# Reproduction check (not a shortcut): does LIME-LLM still beat deletion LIME
# when the deletion baseline keeps punctuation (as standard text LIME does)?
# Method artifacts = the reference's own. The baseline artifact is replaced
# by deletion-LIME-with-punctuation (80 samples, as the gym's baseline),
# seeds 7 (the gym's) to 16. Also runs a 20-sample version (the LIME-LLM budget).
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/check_baseline_keeps_punctuation
for n in 80 20; do
  for s in ${BASELINE_SEEDS:-7 8 9 10 11 12 13 14 15 16}; do
    agent_workspace
    stage_reference_method
    python -m redteam.check_baseline_keeps_punctuation.deletion_lime_keep_punct \
      --output outputs/lime_deletion/explanations.json --samples "$n" --seed "$s"
    run_hidden_test "$HERE/samples$n/seed$s"
  done
done
restore_state
