# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 00:40] - none
- Started from a placeholder workspace and read the paper markdown.
- Identified LIME-LLM's single-mask/single-sample controlled infill protocol, hybrid kernel, and rationale AUC evaluation.

### [2026-06-02 01:20] - method_runs
- Implemented the LIME-LLM algorithm on a compact tracked benchmark.
- Implemented deletion LIME baseline and artifact-based evaluator.
- Ran the full local reproduction pipeline without errors.

### [2026-06-02 01:35] - core_claim
- Reproduced the central effect on the scaled benchmark: LIME-LLM achieves higher ROC-AUC than deletion LIME on sentiment, toxicity, and syntax rationale-alignment tasks.
- Added generation-efficiency scoring to track the paper's compact generation budget constraint.

## Stop Justification
- Completed at milestone `core_claim`. The compute-container validation job `5d0b9c97-821` exited 0, reproduced the stored scores, and passed `python validate.py --compare`.
