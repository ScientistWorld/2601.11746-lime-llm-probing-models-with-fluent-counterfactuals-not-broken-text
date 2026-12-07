# Evaluation

## How a method is run

A method is an **explainer process**, registered as `scripts/explainers/<name>.sh`. The reference slot is `lime_llm`. The evaluator launches every registered explainer and talks to it over a socket whose file descriptor is in `ORACLE_FD`. `method/oracle_client.py` implements the explainer side. Messages are JSON lines.

- evaluator → explainer: `{"type": "instance", "instance_id", "task", "text", "tokens", "class_names", "predicted_label", "original_probs", "budget", "seed"}`, one instance at a time.
- explainer → evaluator: `{"type": "query", "texts": [...], "masks": [[0|1 per token], ...], "weights": [w in [0,1], ...], "variant_weights": {name: [...]}}`.
  - Each text counts against the budget of 20 queries per instance.
  - Each text comes with the token mask it realises (1 = that original token appears verbatim) and a proximity weight.
  - The evaluator answers `{"type": "probs", "probs": [{class: p}, ...]}`.
- explainer → evaluator: `{"type": "explanation", "target": "prob" | "logit", "ridge_alpha": a}` closes the instance. `target` defaults to `"prob"` and `ridge_alpha` to 1.0, with a allowed in [0.001, 1000].

The evaluator, not the explainer, computes the attributions:

1. **Mask check.** Tokens with mask 1 must appear verbatim and in order in the text, and nothing may be added between kept neighbours. Anything else fails the run. A token with mask 0 whose own text still appears in its slot's replacement is counted as present.
2. **Surrogate fit.** It fits a weighted ridge regression of the classifier's probability (or logit) for the predicted class on the masks. The original input is an extra row with weight 1.
3. **Attributions.** The fitted coefficients are the token attributions. Tokens that are never changed get 0.

Attribution scores written by the explainer are ignored. `variant_weights` produce extra, unranked fits, which appear on the train split in `scoring/diagnostics_train.json`.

## Metrics

Every metric is computed per instance from the ordering of the attributions, then averaged per task. Ties count half (random tie-breaking), never by position.

- `roc_auc`: primary. Rationale tokens ranked above the other tokens.
- `pr_auc`: average precision.
- `topk_rationale_recall`: share of rationale tokens among the top-k, where k is the number of rationale tokens.
- `rationale_ndcg`: expected nDCG of the rationale tokens.
- `planted_trigger_auc` (experiment `blackbox_faithfulness`): constraint metric.
  - Probe instances answer from the real classifier mixed with a dominant trigger word that is not part of the rationale.
  - The metric is the share of the other tokens ranked below the trigger.

## Fail-closed rules

A run gets the worst value (0) in **every** metric of every experiment if any of these happens:
- it crashes or breaks the protocol;
- it exceeds the budget;
- a mask contradicts its text;
- a weight is outside [0, 1] or not finite;
- the `lime_llm` slot is not registered;
- a byte-identical copy of a classifier's weights is found in the workspace;
- the mean planted-trigger AUC is below **0.9**.

The classifier weights are unreadable while explainers run. So are the held-out instances and their rationales.

## Splits

| | visible train (`eval/train/train_set.json`) | hidden test (`eval/test/`, not visible) |
|---|---|---|
| scored instances per task | 50 | 400 |
| planted-trigger probes per task | 20 | 50 |
| command | `bash scripts/evaluate_train.sh` → `scoring/scores_train.json` | `bash scripts/evaluate_test.sh` → `scoring/scores_test.json` |

Both splits use the same sources, filters, protocol and metrics. `bash scripts/evaluate.sh` scores the train split into `scoring/scores.json`.

## Baseline

`lime_standard` is computed by the evaluator itself for every run. It is text LIME with the official defaults (bag-of-words deletion, cosine kernel of width 25, ridge alpha 1), at the same 20 queries, explaining the predicted class.

`baseline/lime_deletion.py` is the same algorithm written as an explainer. It is a minimal example of the protocol.

## Seeds and noise

Each instance's `seed` is fixed by the evaluator. On the hidden test, rerunning the reference with a different internal seed moves the weighted rank by about 0.01 (paired SE of the difference: 0.014). Standard LIME sits 0.046 below the reference.
