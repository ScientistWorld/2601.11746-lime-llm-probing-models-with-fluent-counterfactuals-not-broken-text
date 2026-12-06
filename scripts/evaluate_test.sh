#!/bin/bash
# Hidden-test evaluation. No arguments.
#
# Runs every explainer registered as scripts/explainers/<name>.sh on the
# held-out instances (which live only in eval/test/) through the evaluator's
# black-box oracle, computes the lime_standard baseline, and writes every
# method's numbers to scoring/scores_test.json. A missing, crashing or
# invalid explainer is scored with the worst value of every metric.

set -euo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json

python -m eval.test.evaluate --output scoring/scores_test.json
