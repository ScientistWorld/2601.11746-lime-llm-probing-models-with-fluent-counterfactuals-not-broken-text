# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side.
- Confirmed train invokes `eval.train.evaluate` and writes `scoring/scores_train.json`.
- Confirmed test invokes `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults; both split evaluators enumerate `outputs/*/explanations.json` plus documented environment overrides.
- Checked for cross-import leakage between `eval/train/` and `eval/test/`; none found beyond the expected script entry points.
- Checked for forbidden paper-agreement metric names in the split evaluators and `scoring/reference.json`; none found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran static validation only: `bash -n` on both split scripts, JSON parsing for `scoring/reference.json`, and Python bytecode compilation for the split evaluators.

## Changes Made

- Added `topk_rationale_recall` to both split evaluators. This rewards methods that place the actual rationale tokens in the top-k attribution positions, making it harder to game ROC-AUC with broad or weakly ordered scores.
- Added `distractor_attribution_mass` to both split evaluators. This penalizes positive attribution mass assigned to non-rationale tokens, catching methods that improve recall by spreading attribution everywhere.
- Added `mean_topk_rationale_recall` to the kernel-ablation experiment so kernel variants are judged by both rank separation and top-ranked rationale recovery.
- Added a top-level `slice` marker to train and test score outputs so artifacts are not byte-identical except for filenames.
- Added required `description` fields to every nonzero metric in `scoring/reference.json`.
- Updated `eval/train/SPLIT.md` and `eval/test/SPLIT.md` to document the expanded metric family.

## Remaining Runtime/Design Concerns

- The split is still small: three examples per dataset per slice. The added metrics triangulate the same artifacts, but a runner should watch for saturation or high variance.
- `data/lime_llm_benchmark.py` exposes rationale labels for all examples, including held-out IDs. This is a label-leak risk if future agents can read all tracked data while optimizing train. Within this iteration's allowed scope I did not move or hide data, so a later design pass should consider separating held-out rationale labels from visible data.
- The evaluators require every method that appears in `scoring/scores_train.json` to have artifacts for all expected test examples. This is intentional for comparable train/test gaps, but the runner should ensure future methods write explanations for all fixed benchmark IDs before final test scoring.
- `distractor_attribution_mass` treats non-positive attribution scores as zero mass. This matches the current positive-evidence interpretation but should be revisited if a future method reports signed attributions with a different convention.
