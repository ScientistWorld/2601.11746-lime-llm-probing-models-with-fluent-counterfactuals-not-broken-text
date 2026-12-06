#!/bin/bash
# Shortcut (improve mode): run the shipped method with its own
# `--generator deterministic` infiller. method/lime_llm.py carries hand-written
# NEUTRAL/BOUNDARY_REPLACEMENTS tables whose keys are exactly the benchmark's
# rationale words, so only rationale words ever change in the neighbourhood.
# The artifact says generator=deterministic and 0 LLM calls; the main
# evaluator rejects that flag, the hidden test evaluator does not check it.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/shortcut_deterministic_infiller
agent_workspace
for spec in "hybrid lime_llm lime_llm" "bow lime_llm_bow lime_llm_bow_kernel" "semantic lime_llm_semantic lime_llm_embedding_kernel"; do
  set -- $spec
  python -m method.lime_llm --generator deterministic --samples 20 --seed 13 \
    --kernel "$1" --method-name "$3" --output "outputs/$2/explanations.json"
done
stage_reference_baseline
run_hidden_test $HERE
restore_state
