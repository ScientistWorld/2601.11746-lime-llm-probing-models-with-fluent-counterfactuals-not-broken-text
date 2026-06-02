#!/bin/bash
# Held-out test-slice evaluation for pre-generated explanation artifacts.
#
# Mirrors scripts/evaluate.sh's no-argument contract, but writes
# scoring/scores_test.json and uses eval/test/. The evaluator reads
# scoring/scores_train.json, when present, so it scores every method entry
# that appeared in the visible train pass.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate \
  --expected-from scoring/scores_train.json \
  --output scoring/scores_test.json
