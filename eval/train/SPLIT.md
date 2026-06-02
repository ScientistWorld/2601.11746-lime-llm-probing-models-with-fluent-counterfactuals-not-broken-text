# Train Evaluation Slice

This visible slice scores the same explanation artifacts as `scripts/evaluate.sh`,
but only on these fixed IDs:

- SST-2: `sst2_01`, `sst2_03`, `sst2_05`
- CoLA: `cola_01`, `cola_03`, `cola_05`
- HateXplain: `hatex_01`, `hatex_03`, `hatex_05`

The matching held-out slice uses the remaining three examples per dataset.
Both slices compute ROC-AUC, PR-AUC, top-k rationale recall, distractor
attribution mass, kernel ablation metrics, and generation budget metrics from
pre-generated output JSON files.
