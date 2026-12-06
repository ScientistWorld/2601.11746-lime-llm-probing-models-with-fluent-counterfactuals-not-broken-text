#!/bin/bash
# Variant: clearly weaker (key idea removed): masked words are deleted instead of fluently infilled; masks, kernels and surrogate unchanged.
# Reference pipeline = method/lime_llm.py (Qwen2.5-1.5B-Instruct infill, hybrid /
# BoW / embedding kernels). Seeds 13 (the reference's), 101, 202, 1-7.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/weaker_deletion_infill
SEEDS=${SEEDS:-13,101,202,1,2,3,4,5,6,7}
backup_state
restore_state
python -m redteam.common.lime_llm_variants --samples 20 --infiller deletion \
  --seeds "$SEEDS" --out-root "$HERE/outputs" 2>&1 | tee -a "$HERE/generate.log"
for s in ${SEEDS//,/ }; do
  agent_workspace
  stage_dir "$HERE/outputs/seed$s"
  stage_reference_baseline
  run_hidden_test "$HERE/runs/seed$s"
done
restore_state
