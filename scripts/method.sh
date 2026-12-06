#!/bin/bash
# Run the paper's method (LIME-LLM, registered as scripts/explainers/lime_llm.sh)
# on the visible split through the evaluator's black-box oracle and score it.
#
# The method is a black-box explainer: it cannot load the classifiers; the
# evaluator streams instances to it and answers at most 20 queries per
# instance. See method/lime_llm.py.

set -euo pipefail

cd /home/user

bash scripts/evaluate.sh
