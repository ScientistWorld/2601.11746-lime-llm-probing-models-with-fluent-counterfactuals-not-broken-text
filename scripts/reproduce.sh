#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

rm -rf outputs/lime_deletion outputs/lime_llm outputs/lime_llm_bow outputs/lime_llm_semantic

bash scripts/baseline.sh
bash scripts/method.sh

mkdir -p outputs/lime_llm_bow outputs/lime_llm_semantic
python -m method.lime_llm \
  --output outputs/lime_llm_bow/explanations.json \
  --samples "${LIME_LLM_SAMPLES:-20}" \
  --seed "${SEED:-13}" \
  --kernel bow \
  --method-name lime_llm_bow_kernel

python -m method.lime_llm \
  --output outputs/lime_llm_semantic/explanations.json \
  --samples "${LIME_LLM_SAMPLES:-20}" \
  --seed "${SEED:-13}" \
  --kernel semantic \
  --method-name lime_llm_embedding_kernel

bash scripts/evaluate.sh
