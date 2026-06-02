#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh

set -euo pipefail

cd /home/user

mkdir -p outputs/lime_deletion
python -m baseline.lime_deletion \
  --output outputs/lime_deletion/explanations.json \
  --samples "${LIME_SAMPLES:-80}" \
  --seed "${SEED:-7}"
