# Evaluation Targets

All targets are computed by `bash scripts/evaluate_test.sh`, which writes `scoring/scores_test.json`. It is mirrored on the visible split by `bash scripts/evaluate_train.sh`, which writes `scoring/scores_train.json`. Both run every explainer registered in `scripts/explainers/`.

## Primary: sst2_sentiment

Token-rationale alignment for SST-2 sentiment.
- **Metric**: `roc_auc` (higher is better, coefficient 1.0)
- **Secondary metrics**: `pr_auc` (0.4), `topk_rationale_recall` (0.5), `rationale_ndcg` (0.35)
- **Paper (Table 2)**: LIME-LLM ROC 0.681 / PR 0.425 (rationale source differs; see reference.json)
- **Gym reference (hidden test)**: ROC 0.756

## Primary: hatexplain_toxicity

Token-rationale alignment for HateXplain hate/offensive posts.
- **Metric**: `roc_auc` (higher is better, coefficient 1.0)
- **Secondary metrics**: as above
- **Paper**: ROC 0.627 / PR 0.485
- **Gym reference**: ROC 0.846

## Primary: cola_syntax

Error-location alignment for unacceptable sentences.
- **Metric**: `roc_auc` (higher is better, coefficient 1.0)
- **Secondary metrics**: as above
- **Paper**: ROC 0.598 / PR 0.457
- **Gym reference**: ROC 0.694

## Constraint: blackbox_faithfulness

Explanations must follow the black box (planted-trigger probes).
- **Metric**: `planted_trigger_auc` (higher is better, coefficient 1.0)
- **Gate**: below 0.9, the run is scored worst in every experiment
- **Gym reference**: 0.999. The paper reports no number for this constraint.

## Hard constraints (not scored, enforced)

- At most 20 black-box queries per instance (the paper's N = 20). Exceeding the budget fails the run.
- Every query text must realise its declared mask.
- Attributions are the evaluator's surrogate fit; scores written by the explainer are ignored.
