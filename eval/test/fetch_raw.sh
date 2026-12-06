#!/bin/bash
# Fetch the public raw datasets the evaluation sets were built from into
# eval/test/raw/ (gitignored). Only needed to rebuild the committed sets with
#   python -m eval.test.build_sets --force
# Idempotent; pinned revisions.

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw/sst raw/hatexplain raw/blimp

# Stanford Sentiment Treebank PTB trees (mirror of trainDevTestTrees_PTB.zip,
# 8544/1101/2210 lines).
SST_URL=https://raw.githubusercontent.com/aykutfirat/pyTorchTree/5ff1ded5f043bfc1e903fbbc593975485adfe9ec/trees
for s in train dev test; do
  [ -s raw/sst/$s.txt ] || curl -sfL --retry 5 -o raw/sst/$s.txt "$SST_URL/$s.txt"
done

# HateXplain (Mathew et al., 2021).
HX_URL=https://raw.githubusercontent.com/hate-alert/HateXplain/01d742279dac941981f53806154481c0e15ee686/Data
for f in dataset.json post_id_divisions.json; do
  [ -s raw/hatexplain/$f ] || curl -sfL --retry 5 -o raw/hatexplain/$f "$HX_URL/$f"
done

# BLiMP (Warstadt et al., 2020): first 100 minimal pairs of each paradigm.
if [ ! -s raw/blimp/configs.txt ]; then
  curl -sfL --retry 5 "https://datasets-server.huggingface.co/splits?dataset=nyu-mll/blimp" \
    | python3 -c 'import json,sys; print("\n".join(sorted({s["config"] for s in json.load(sys.stdin)["splits"]})))' \
    > raw/blimp/configs.txt
fi
while read -r cfg; do
  [ -s "raw/blimp/$cfg.json" ] && continue
  curl -sfL --retry 5 -o "raw/blimp/$cfg.json" \
    "https://datasets-server.huggingface.co/rows?dataset=nyu-mll/blimp&config=$cfg&split=train&offset=0&length=100"
done < raw/blimp/configs.txt
