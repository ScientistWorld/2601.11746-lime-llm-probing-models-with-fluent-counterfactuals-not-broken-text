# Evaluation

## Metrics

The primary metric is token-level ROC-AUC between attribution scores and binary rationale labels. Higher ROC-AUC means rationale tokens are ranked above non-rationale tokens more often.

The secondary benefit metric is token-level PR-AUC. Higher PR-AUC rewards precise recovery of sparse rationale spans.

The generation-budget constraint is measured by LLM API calls per instance and samples per explanation. Lower is better; methods should not improve rationale alignment only by spending many more generation calls.

The secondary variant-comparison metric is mean ROC-AUC across the three task families when only one locality-scoring component is changed. It checks whether alternative ways of weighting nearby examples change rationale alignment while the task, labels, and predictor stay fixed.

## Baselines and Targets

Reference targets come from the paper's Table 2 for SST-2, HateXplain, and CoLA rationale alignment. The standard black-box baseline is deletion-based LIME. The paper also reports Partition SHAP, Integrated Gradients, and LLiMe as comparison points.

The locality-variant target comes from the paper's Table 3.

## Evaluation Protocol

Run the method to write explanation artifacts containing tokens, binary rationale labels, and attribution scores. Then run `bash scripts/evaluate.sh`, which reads those artifacts and writes `scoring/scores.json`. Evaluation code must not import method code.

The paper evaluates 50 instances each from SST-2, HateXplain, and CoLA under a correctness filter. This reproduction uses a compact tracked substitute benchmark with the same task types and token-rationale scoring contract.
