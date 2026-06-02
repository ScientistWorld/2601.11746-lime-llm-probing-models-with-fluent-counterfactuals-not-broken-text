# Scientist Constraints

## Data

Use the tracked benchmark examples in `data/lime_llm_benchmark.py` for reported scores. Do not add external sentiment, toxicity, grammar, or rationale datasets to improve `scoring/scores.json`; doing so would change the evaluation population rather than improve the explanation method.

## Black-Box Predictor

Use the benchmark black-box predictor exposed by `data/lime_llm_benchmark.py` for the reported benchmark scores. The task is local explanation of a fixed classifier. Changing the predictor can make rationales easier or harder and invalidates comparisons.

## Evaluation Artifacts

Methods must write explanation artifacts with tokens, binary rationale labels, attribution scores, and neighborhood metadata in the same schema used by `outputs/*/explanations.json`. The evaluator must read those artifacts and must not call method code.

## Generation Budget

For the main proposed-method comparison, keep the paper-scale budget of 20 neighborhood samples per explanation and one batched generation call per instance. Additional exploratory runs may use other budgets, but the score submitted for `generation_efficiency` must report the actual budget used.

## Kernel Ablation

For `kernel_ablation`, change only the locality-weighting component being compared. Keep the same examples, black-box predictor, random seed, artifact-generation budget, and attribution-output schema so the comparison isolates locality scoring.

## Compliance Checklist

- [ ] Reported scores use only the tracked benchmark examples
- [ ] Reported scores use the fixed benchmark black-box predictor
- [ ] Evaluation reads artifacts rather than rerunning the method internally
- [ ] `samples_per_explanation` and `llm_api_calls_per_instance` are reported honestly
- [ ] `eval/` does not import from `method/`
- [ ] Kernel ablation variants change only the proximity weighting function
