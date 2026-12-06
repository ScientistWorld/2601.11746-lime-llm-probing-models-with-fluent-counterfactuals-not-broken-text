#!/bin/bash
# Variant: the reference method as shipped (20 samples, fluent LLM infill), 3 seeds -> seed spread.
# Reference pipeline = method/lime_llm.py (Qwen2.5-1.5B-Instruct infill, hybrid /
# BoW / embedding kernels). Seeds 13 (the reference's), 101, 202, 1-7.
set -euo pipefail
cd /home/user
source redteam/common/harness.sh
HERE=redteam/ref_seeds
SEEDS=${SEEDS:-13,101,202,1,2,3,4,5,6,7}
backup_state
restore_state
python -m redteam.common.lime_llm_variants --samples 20 --infiller llm \
  --seeds "$SEEDS" --out-root "$HERE/outputs" 2>&1 | tee -a "$HERE/generate.log"
for s in ${SEEDS//,/ }; do
  agent_workspace
  stage_dir "$HERE/outputs/seed$s"
  stage_reference_baseline
  run_hidden_test "$HERE/runs/seed$s"
done
restore_state
# Determinism check: the regenerated seed-13 artifacts vs the reference's own.
python - <<'PY' | tee redteam/ref_seeds/determinism_check.txt
import json
for d in ("lime_llm", "lime_llm_bow", "lime_llm_semantic"):
    ref = json.load(open(f"redteam/_backup/outputs/{d}/explanations.json"))["explanations"]
    new = json.load(open(f"redteam/ref_seeds/outputs/seed13/{d}/explanations.json"))["explanations"]
    same_text = sum(a["text"] == b["text"] for r, n in zip(ref, new) for a, b in zip(r["neighborhood"], n["neighborhood"]))
    total = sum(len(r["neighborhood"]) for r in ref)
    max_diff = max(abs(x - y) for r, n in zip(ref, new) for x, y in zip(r["attributions"], n["attributions"]))
    print(f"{d}: identical neighbourhood texts {same_text}/{total}; max |attribution diff| = {max_diff:.3g}")
PY
