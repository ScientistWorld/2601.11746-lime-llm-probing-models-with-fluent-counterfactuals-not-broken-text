# Visible Train Split

- `train_set.json` holds 50 scored instances per task plus 20 planted-trigger probes per task, with their rationales.
- The sources are the SST dev split, the HateXplain validation split and the odd BLiMP pair ids. The same filters as the hidden test apply.
- `bash scripts/evaluate_train.sh` (or `bash scripts/evaluate.sh`) runs every explainer registered in `scripts/explainers/` through the same oracle protocol, budget, evaluator-side surrogate fit, metrics and fail-closed rules as the hidden test.
- It writes `scoring/scores_train.json` (or `scoring/scores.json`), plus unranked kernel-variant diagnostics in `scoring/diagnostics_train.json`.
- The classifier weights are unreadable while explainers run.
