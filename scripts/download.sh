#!/bin/bash
# Download all models needed for this environment (idempotent).
#
# Run on a node with internet access BEFORE submitting compute jobs.
# Every file is fetched from a pinned Hugging Face revision with curl, so the
# script needs no Python packages and works from an empty data/downloads/.
#
# Estimated total download size: ~47 GB
#   - black-box classifiers (BERT-base, fine-tuned), 3 x 418 MB:
#       textattack/bert-base-uncased-SST-2, textattack/bert-base-uncased-CoLA,
#       Hate-speech-CNERG/bert-base-uncased-hatexplain
#     The evaluators verify these weights by SHA-256.
#   - LLM infiller: Qwen/Qwen2.5-7B-Instruct (15 GB)
#   - smaller infiller used in an ablation: Qwen/Qwen2.5-1.5B-Instruct (3 GB)
#   - larger infiller used in an ablation: Qwen/Qwen2.5-14B-Instruct (30 GB)
#   - proximity-kernel embedder: sentence-transformers/all-mpnet-base-v2 (420 MB)
#
# The evaluation instances are committed (eval/train/train_set.json and the
# hidden eval/test/test_set.json). The public raw datasets they were built
# from are fetched by eval/test/fetch_raw.sh, which this script calls when
# eval/test/ is present.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p data/downloads

hf_fetch() {  # repo revision dest file...
  local repo="$1" rev="$2" dest="$3"; shift 3
  if [ -L "$dest" ] && [ ! -e "$dest" ]; then rm "$dest"; fi
  mkdir -p "$dest"
  local f
  for f in "$@"; do
    [ -s "$dest/$f" ] && continue
    mkdir -p "$(dirname "$dest/$f")"
    curl -sfL --retry 5 --retry-delay 5 -o "$dest/$f.part" \
      "https://huggingface.co/$repo/resolve/$rev/$f"
    mv "$dest/$f.part" "$dest/$f"
  done
}

BERT_FILES="config.json pytorch_model.bin special_tokens_map.json tokenizer_config.json vocab.txt"
hf_fetch textattack/bert-base-uncased-SST-2 95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2 \
  data/downloads/bert-base-uncased-SST-2 $BERT_FILES
hf_fetch textattack/bert-base-uncased-CoLA 5fed03dd6bc5f0b40e86cb04cd1a16eb404ba391 \
  data/downloads/bert-base-uncased-CoLA $BERT_FILES
hf_fetch Hate-speech-CNERG/bert-base-uncased-hatexplain e487c81b768c7532bf474bd5e486dedea4cf3848 \
  data/downloads/bert-base-uncased-hatexplain $BERT_FILES

hf_fetch sentence-transformers/all-mpnet-base-v2 e8c3b32edf5434bc2275fc9bab85f82640a19130 \
  data/downloads/all-mpnet-base-v2 \
  1_Pooling/config.json config.json config_sentence_transformers.json data_config.json \
  model.safetensors modules.json sentence_bert_config.json special_tokens_map.json \
  tokenizer.json tokenizer_config.json vocab.txt

hf_fetch Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28 \
  data/downloads/Qwen2.5-7B-Instruct \
  LICENSE config.json generation_config.json merges.txt model.safetensors.index.json \
  tokenizer.json tokenizer_config.json vocab.json \
  model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
  model-00003-of-00004.safetensors model-00004-of-00004.safetensors

hf_fetch Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  data/downloads/Qwen2.5-1.5B-Instruct \
  LICENSE config.json generation_config.json merges.txt model.safetensors \
  tokenizer.json tokenizer_config.json vocab.json

hf_fetch Qwen/Qwen2.5-14B-Instruct cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 \
  data/downloads/Qwen2.5-14B-Instruct \
  LICENSE config.json generation_config.json merges.txt model.safetensors.index.json \
  tokenizer.json tokenizer_config.json vocab.json \
  model-00001-of-00008.safetensors model-00002-of-00008.safetensors \
  model-00003-of-00008.safetensors model-00004-of-00008.safetensors \
  model-00005-of-00008.safetensors model-00006-of-00008.safetensors \
  model-00007-of-00008.safetensors model-00008-of-00008.safetensors

if [ -f eval/test/fetch_raw.sh ]; then
  bash eval/test/fetch_raw.sh
fi
