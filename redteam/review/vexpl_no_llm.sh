#!/bin/bash
# Review probe (train split): the reference pipeline with every use of the LLM removed.
cd "$(dirname "$0")/../.."
exec python -m method.lime_llm --infill delete --prior none
