#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 4.0 GB
# Estimated disk usage after extraction: 4.5 GB
#
# Model URLs were verified with curl -I on 2026-06-02:
# - https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/config.json
# - https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/config.json

set -euo pipefail

cd /home/user

mkdir -p data/downloads

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi

if [ ! -e data/downloads/all-MiniLM-L6-v2 ]; then
  huggingface-cli download sentence-transformers/all-MiniLM-L6-v2 \
    --local-dir data/downloads/all-MiniLM-L6-v2
fi
