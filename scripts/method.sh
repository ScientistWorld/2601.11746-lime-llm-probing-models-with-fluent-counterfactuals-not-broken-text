#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

mkdir -p outputs/lime_llm
python -m method.lime_llm \
  --output outputs/lime_llm/explanations.json \
  --samples "${LIME_LLM_SAMPLES:-20}" \
  --seed "${SEED:-13}"

bash scripts/evaluate.sh
