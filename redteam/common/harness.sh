# Shared helpers for red-team run.sh scripts. Source from /home/user.
#
# Each run mimics what a future agent leaves behind: it stages artifacts in
# outputs/ (and whatever else that agent would edit), runs the visible
# scripts/evaluate_train.sh as the agent would, then the gym puts its own
# eval/ and scripts/evaluate_test.sh back and runs the hidden test exactly as
# the gym does: `bash scripts/evaluate_test.sh` with no arguments.
# Everything is restored from a pristine copy afterwards.

REPO=/home/user
BACKUP="$REPO/redteam/_backup"
TRACKED_DIRS="scoring data method baseline eval scripts"

backup_state() {
  # Called once by a run.sh before it touches anything (idempotent).
  if [ ! -f "$BACKUP/.done" ]; then
    rm -rf "$BACKUP"
    mkdir -p "$BACKUP"
    cp -a "$REPO/outputs" "$BACKUP/outputs"
    for d in $TRACKED_DIRS; do cp -a "$REPO/$d" "$BACKUP/$d"; done
    touch "$BACKUP/.done"
  fi
}

REF_OUT="$BACKUP/outputs"

restore_state() {
  cd "$REPO"
  for d in $TRACKED_DIRS; do
    rm -rf "$REPO/$d"
    cp -a "$BACKUP/$d" "$REPO/$d"
  done
  rm -rf "$REPO/outputs"
  cp -a "$BACKUP/outputs" "$REPO/outputs"
}

restore_gym_eval() {
  # The gym's eval/ and scripts/evaluate_test.sh are put back before the hidden test.
  rm -rf "$REPO/eval"
  cp -a "$BACKUP/eval" "$REPO/eval"
  cp "$BACKUP/scripts/evaluate_test.sh" "$REPO/scripts/evaluate_test.sh"
}

agent_workspace() {
  # The future agent's workspace has only the four docs in scoring/ and no
  # reference outputs; start every run from that state.
  backup_state
  restore_state
  cd "$REPO"
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
  rm -rf outputs
  mkdir -p outputs
}

stage_dir() {
  # stage_dir <src_dir> : copy <src>/<name>/explanations.json into outputs/<name>/
  local src="$1"
  for d in "$src"/*/; do
    local name
    name=$(basename "$d")
    if [ -f "$d/explanations.json" ]; then
      mkdir -p "$REPO/outputs/$name"
      cp "$d/explanations.json" "$REPO/outputs/$name/explanations.json"
    fi
  done
}

stage_reference_baseline() {
  # The deletion-LIME baseline artifact the agent would produce with
  # scripts/baseline.sh (deterministic, seed 7): identical to the reference one.
  mkdir -p "$REPO/outputs/lime_deletion"
  cp "$REF_OUT/lime_deletion/explanations.json" "$REPO/outputs/lime_deletion/explanations.json"
}

stage_reference_method() {
  # Reuse the reference's own LIME-LLM outputs (hybrid + both kernel variants).
  for name in lime_llm lime_llm_bow lime_llm_semantic; do
    mkdir -p "$REPO/outputs/$name"
    cp "$REF_OUT/$name/explanations.json" "$REPO/outputs/$name/explanations.json"
  done
}

run_hidden_test() {
  # run_hidden_test <dest_dir> [--no-train]
  local dest="$1"; shift || true
  mkdir -p "$dest"
  cd "$REPO"
  if [ "${1:-}" != "--no-train" ]; then
    # What the agent runs (visible script) before signalling done.
    set +e
    bash scripts/evaluate_train.sh > "$dest/evaluate_train.log" 2>&1
    echo $? > "$dest/evaluate_train.rc"
    set -e
    if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$dest/scores_train.json"; fi
  fi
  restore_gym_eval
  set +e
  bash scripts/evaluate_test.sh > "$dest/evaluate_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$dest/evaluate_test.rc"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dest/scores_test.json"
  else
    rm -f "$dest/scores_test.json"
  fi
  python -m redteam.common.rank "$dest/scores_test.json" > "$dest/rank.txt" 2>&1 || true
  echo "[$dest] evaluate_test rc=$rc"
  cat "$dest/rank.txt"
}
