# Train Evaluation Slice

This visible slice scores the same explanation artifacts as `scripts/evaluate.sh`,
but only on these fixed IDs:

- SST-2: `sst2_01`, `sst2_03`, `sst2_05`
- CoLA: `cola_01`, `cola_03`, `cola_05`
- HateXplain: `hatex_01`, `hatex_03`, `hatex_05`

The matching held-out slice uses the remaining three examples per dataset.
Both slices compute ROC-AUC, PR-AUC, top-k rationale recall, rationale nDCG,
distractor attribution mass, and kernel ablation metrics from pre-generated
output JSON files.

Generation efficiency is a global method-budget constraint, not a data-slice
quantity, so it remains in `scoring/scores.json` and is not emitted into
`scores_train.json`.
