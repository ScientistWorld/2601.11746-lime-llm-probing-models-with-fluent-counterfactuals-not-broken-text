# Progress

## Current state

The gym was rebuilt and hardened in iteration 11; see `HARDENING.md` for the full account.

- **Data:**
  - SST-2 sentences with crowd word-sentiment rationales;
  - HateXplain hate/offensive posts with annotator rationales;
  - BLiMP minimal pairs (error location), standing in for CoLA.
  - Only instances the frozen classifier predicts correctly are used.
  - Hidden test: 400 scored + 50 planted-trigger probes per task, in `eval/test/`. Visible train: 50 + 20 per task, in `eval/train/`.
- **Black boxes:** public BERT-base checkpoints, pinned and SHA-256 verified. They are reachable only through the evaluator's oracle, with 20 queries per instance.
- **Method:** `method/lime_llm.py`, registered as `scripts/explainers/lime_llm.sh`. It implements:
  - Single Mask – Single Sample infilling with a Qwen2.5-7B-Instruct infiller;
  - neutral/boundary strategies and LLM-prior intelligent masking;
  - the hybrid BoW + all-mpnet-base-v2 kernel.
  - The evaluator fits the paper's weighted ridge surrogate on the method's masks, weights and the oracle's answers.
- **Baseline:** standard LIME (official defaults, 20 queries, predicted class), computed by the evaluator.

## Results (hidden test, ROC-AUC SST-2 / HateXplain / CoLA)

| run | ROC-AUC | rank vs reference |
|---|---|---|
| LIME-LLM reference | 0.756 / 0.846 / 0.694 | – |
| standard LIME | 0.747 / 0.824 / 0.668 | −0.046 ± 0.016 |
| 14B infiller | 0.773 / 0.844 / 0.714 | +0.035 ± 0.014 |
| 1.5B infiller | 0.693 / 0.822 / 0.649 | −0.088 ± 0.017 |
| seed replicate | – | −0.001 ± 0.014 |

The kernel ablation does not separate the kernels (Δ ≤ 0.003).

## Deviations from the paper

- Local Qwen2.5-7B infiller instead of Claude Sonnet 4.5.
- Public rationale sources instead of the paper's annotated test sets; BLiMP instead of CoLA.
- Public BERT checkpoints.
- The paper's LIME numbers come from the official default explaining a fixed class. The gym's LIME is budget-matched and explains the predicted class.
