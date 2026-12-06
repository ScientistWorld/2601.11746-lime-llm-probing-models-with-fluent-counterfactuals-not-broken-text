#!/bin/bash
# Reference explainer (the submission slot scored as `lime_llm`): the paper's
# LIME-LLM with a Qwen2.5-7B-Instruct infiller, the all-mpnet-base-v2 hybrid
# proximity kernel and N = 20 neighbourhood samples per instance.
# Launched by the evaluators; talks to the black-box oracle via $ORACLE_FD.
# --emit-kernel-variants adds the BoW-only / embedding-only kernel fits of the
# same neighbourhood, reported as unranked train diagnostics.
cd "$(dirname "$0")/../.."
exec python -m method.lime_llm --emit-kernel-variants
