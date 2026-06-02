# Evaluation Targets

## Primary: sst2_sentiment

Tests token-level rationale alignment for binary sentiment examples.

- **Metric**: `roc_auc` (higher is better)
- **Secondary metric**: `pr_auc` (higher is better)
- **How to run**: produce explanation artifacts, then run `bash scripts/evaluate.sh`

## Primary: hatexplain_toxicity

Tests token-level rationale alignment for toxic-language examples.

- **Metric**: `roc_auc` (higher is better)
- **Secondary metric**: `pr_auc` (higher is better)
- **How to run**: produce explanation artifacts, then run `bash scripts/evaluate.sh`

## Primary: cola_syntax

Tests token-level rationale alignment for unacceptable grammatical examples.

- **Metric**: `roc_auc` (higher is better)
- **Secondary metric**: `pr_auc` (higher is better)
- **How to run**: produce explanation artifacts, then run `bash scripts/evaluate.sh`

## Constraint: generation_efficiency

Tests whether rationale alignment is achieved under the paper's compact generation budget.

- **Metric**: `llm_api_calls_per_instance` (lower is better)
- **Metric**: `samples_per_explanation` (lower is better)
- **How to run**: run `bash scripts/evaluate.sh`; the evaluator reads the generated neighborhood size from method artifacts
