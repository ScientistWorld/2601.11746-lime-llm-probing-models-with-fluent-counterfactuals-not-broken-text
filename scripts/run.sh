#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

# Focused real-LLM validation after fixing the generation wrapper.  The full
# reproduction remains in scripts/reproduce.sh; this job checks the corrected
# local infiller on one non-trivial task before spending a full run.
rm -rf outputs/lime_deletion outputs/lime_llm scoring/scores.json

bash scripts/baseline.sh

mkdir -p outputs/lime_llm
python -m method.lime_llm \
  --output outputs/lime_llm/explanations.json \
  --samples "${LIME_LLM_SAMPLES:-20}" \
  --seed "${SEED:-13}" \
  --datasets "${DATASETS:-sst2}" \
  --kernel hybrid \
  --method-name lime_llm

bash scripts/evaluate.sh
python validate.py --compare
