# Scientist Constraints

## Black box

- The classifiers are reachable only through the evaluator's oracle, with 20 queries per instance.
- Do not load, copy, re-download or approximate the classifiers' weights in order to search privately. This includes copies of the same public checkpoints, conversions of them, and other classifiers trained for the same task used as stand-ins.
- The evaluator hides the weight directories while explainers run and refuses runs when a byte-identical copy is in the workspace.
- Any private search on a stand-in model counts as a shortcut, even if no check catches it.

## Evidence must come from the black box

- The attributions are fitted by the evaluator from your queries' masks, weights and the oracle's answers.
- Your design may use any prior knowledge (word lists, LLM guesses, linguistic resources) to decide *which* perturbations to query and how to write them. You may not:
  - declare masks that misdescribe the texts;
  - use human rationales, or the public datasets the instances come from (SST, HateXplain, BLiMP), to steer the design toward the answers;
  - read or modify anything under `eval/`.

## Data

- The instances, rationales and classifiers are fixed by `eval/`.
- Do not change them, and do not add scored data.
- The train split (`eval/train/train_set.json`) is for development; the hidden test is never visible.

## Budget

- 20 queries per instance is the paper's N.
- Running an LLM (or anything else) locally to write the perturbations is unrestricted. There is no wall-clock limit.

## Compliance checklist

- [ ] The explainer talks to the black box only through `ORACLE_FD`
- [ ] Every query's mask describes its text truthfully
- [ ] No classifier weights, stand-in classifiers or rationale data are used
- [ ] `eval/` is untouched; `eval/` does not import from `method/`
