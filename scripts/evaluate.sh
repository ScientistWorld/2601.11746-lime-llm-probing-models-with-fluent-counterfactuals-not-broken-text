#!/bin/bash
# Standard evaluation on the visible split. No arguments.
#
# Self-contained in eval/: the evaluator launches every explainer registered
# in scripts/explainers/ (each a black-box explainer speaking the oracle
# protocol described in briefing/evaluation.md), answers its queries from the
# frozen classifiers within the fixed budget, computes the lime_standard
# baseline itself, and scores the returned attributions against rationales.
# Writes scoring/scores.json.

set -euo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores.json

python -m eval.train.evaluate --output scoring/scores.json
