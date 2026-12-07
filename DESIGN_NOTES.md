# Train/Test Evaluation Design Notes (current)

## Same measurement on both splits

- `scripts/evaluate_train.sh` → `eval/train/evaluate.py` → `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` → `eval/test/evaluate.py` → `scoring/scores_test.json`.
- Both have no arguments and run every explainer in `scripts/explainers/`; the `lime_llm` slot is required.
- Both use the same protocol, budget (20), surrogate fit, metrics, gate (planted-trigger AUC ≥ 0.9) and fail-closed rules.
- `eval/train/` and `eval/test/` hold separate copies of the harness, surrogate, black box, metrics and baseline code. They share no imports, and `eval/` never imports `method/`.

## What the evaluator owns

- The instances and rationales: `eval/test/test_set.json` (hidden, unreadable during runs) and `eval/train/train_set.json`.
- The black-box classifiers, SHA-256 verified and unreadable during runs, plus the scan for weight copies.
- The query budget, the per-instance seeds, the `lime_standard` baseline, the mask verification, the surrogate fit (and therefore the attributions), and the metrics.

## Rebuilding the sets

- `bash eval/test/fetch_raw.sh` fetches the public raw data into `eval/test/raw/` (gitignored).
- `python -m eval.test.build_sets --force` rebuilds both sets inside the GPU container. The rebuild is deterministic; the train set rebuilds byte-identically.

## Hardening analysis

- `redteam/hardening/run_all.py` runs variants and shortcuts through the hidden-test harness. `scripts/run.sh` with `HARDENING=1` reruns it.
- Results are in `redteam/hardening/results/` and `summary.md`.
- The job-B results from the earlier, attribution-writing protocol are archived in `redteam/hardening/results_jobB_old_protocol/`.
