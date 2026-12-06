#!/bin/bash
# Run every red-team shortcut and variant, then summarise.
# CPU-only probes first (seconds), then the GPU LIME-LLM variants.
# Each run.sh stages what an agent would leave behind, runs the hidden test
# (bash scripts/evaluate_test.sh, gym eval/ restored), keeps its scores in its
# folder, and the workspace is restored afterwards.
set -uo pipefail
cd /home/user
source redteam/common/harness.sh

rm -rf "$BACKUP"
backup_state

CPU_RUNS="$(cd redteam && ls -d check_* shortcut_* | tr '\n' ' ')"
GPU_RUNS="ref_seeds better_more_samples weaker_fewer_samples weaker_deletion_infill"
# RUN_ONLY="a b c" restricts to those folders (e.g. a follow-up job adding seeds).
if [ -n "${RUN_ONLY:-}" ]; then
  keep() { for x in $1; do case " $RUN_ONLY " in *" $x "*) printf '%s ' "$x";; esac; done; }
  CPU_RUNS="$(keep "$CPU_RUNS")"
  GPU_RUNS="$(keep "$GPU_RUNS")"
fi
echo "CPU runs: $CPU_RUNS"
echo "GPU runs: $GPU_RUNS"

for d in $CPU_RUNS; do
  [ -n "${SKIP_CPU:-}" ] && break
  echo "=== $d"
  bash "redteam/$d/run.sh" >> "redteam/$d/run.log" 2>&1 || echo "!!! $d run.sh failed (see redteam/$d/run.log)"
  restore_state
  grep -E "rc=|rank\(" "redteam/$d/run.log" || true
done

for d in $GPU_RUNS; do
  [ -n "${SKIP_GPU:-}" ] && break
  echo "=== $d"
  bash "redteam/$d/run.sh" >> "redteam/$d/run.log" 2>&1 || echo "!!! $d run.sh failed (see redteam/$d/run.log)"
  restore_state
  grep -E "rc=|rank\(|seed .*explanations|determinism|identical" "redteam/$d/run.log" || true
done

python -m redteam.common.summarize | tee redteam/summary.md
restore_state
