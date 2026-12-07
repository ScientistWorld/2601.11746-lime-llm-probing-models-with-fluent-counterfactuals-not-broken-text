# Hidden Test Split

- `test_set.json` holds 400 scored instances per task (SST-2, HateXplain, BLiMP-for-CoLA) plus 50 planted-trigger probes per task, with their rationales.
- It is built by `build_sets.py` from the public raw data fetched by `fetch_raw.sh` into `raw/`.
- It is never visible to the method: the evaluator streams instances to the explainer, and the file, `raw/` and the classifier weights are unreadable while the explainer runs.
- `bash scripts/evaluate_test.sh` (no arguments) scores every explainer registered in `scripts/explainers/` and writes `scoring/scores_test.json`.
- Protocol, metrics and fail-closed rules are identical to the train split: see `briefing/evaluation.md`.
- The SST and HateXplain instances come from the datasets' test splits, and the BLiMP instances are the even pair ids. No instance is shared with the train split.
- The builder could fall back to unused validation-split posts for probes, but it did not need to.
