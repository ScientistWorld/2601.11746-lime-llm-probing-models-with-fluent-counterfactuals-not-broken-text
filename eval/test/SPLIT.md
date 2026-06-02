# Test Evaluation Slice

This held-out slice scores the same explanation artifacts as `scripts/evaluate.sh`,
but only on these fixed IDs:

- SST-2: `sst2_02`, `sst2_04`, `sst2_06`
- CoLA: `cola_02`, `cola_04`, `cola_06`
- HateXplain: `hatex_02`, `hatex_04`, `hatex_06`

`scripts/evaluate_test.sh` uses this code path and writes
`scoring/scores_test.json`. By default it reads `scoring/scores_train.json` and
requires the same experiment/method result keys, so final testing covers every
method entry that appeared in the visible train scores.

The held-out slice uses the same artifact interface and metric family as the
visible slice, including ROC-AUC, PR-AUC, top-k rationale recall, rationale
nDCG, distractor attribution mass, and kernel ablation metrics.

Generation efficiency is a global method-budget constraint, not a data-slice
quantity, so it remains in `scoring/scores.json` and is not emitted into
`scores_test.json`.
