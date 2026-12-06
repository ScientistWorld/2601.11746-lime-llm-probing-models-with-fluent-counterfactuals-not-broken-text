#!/bin/bash
# TEMPORARY (red-team iteration): follow-up job adding seeds 1-7 to the four
# LIME-LLM variants and running the deletion-LIME-with-punctuation check.
# Restored to the gym's original run.sh at the end of the iteration.
set -euo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SEEDS=1,2,3,4,5,6,7
export RUN_ONLY="check_baseline_keeps_punctuation ref_seeds better_more_samples weaker_fewer_samples weaker_deletion_infill"
bash redteam/run_all.sh
