# Progress

## What Works

Implemented a compact, runnable LIME-LLM reproduction. The method samples binary masks, generates exactly one controlled neutral or boundary infill per mask while preserving anchors, queries a fixed black-box text classifier, applies a hybrid lexical/semantic proximity kernel, and fits a weighted local linear surrogate for token attributions.

Implemented deletion-based LIME as a baseline and an evaluation pipeline that reads artifacts from `outputs/` and writes `scoring/scores.json`.

The packaged pipeline was verified in the compute container by job `5d0b9c97-821` with exit code 0. After a follow-up validator consistency check, deletion-LIME word-fragment handling was corrected, scores were regenerated, and both `python validate.py` and `python validate.py --compare` pass locally. A fresh CPU scheduler validation has been submitted to rerun the packaged reproduction path.

Continuation audit on 2026-06-02 reran `bash scripts/reproduce.sh && python validate.py --compare` successfully. The audit confirmed that the method is paper-specific rather than a generic surrogate, evaluation is independent from `method/`, and scores are regenerated from output artifacts.

Current milestone is `core_claim_plus`: the scaled benchmark demonstrates the central effect on three task families, and the evaluator also records the paper's generation-budget constraint. A CPU scheduler validation job is being submitted to rerun the packaged path in the compute environment.

## Results

On the tracked scaled benchmark, LIME-LLM improves ROC-AUC over deletion LIME on all three task families:

- SST-2 sentiment: LIME-LLM 0.876263 ROC-AUC vs deletion LIME 0.492424
- HateXplain toxicity: LIME-LLM 0.603509 ROC-AUC vs deletion LIME 0.500000
- CoLA syntax: LIME-LLM 0.535354 ROC-AUC vs deletion LIME 0.500000

The generation-efficiency constraint is also reproduced at 1.0 LLM-style call per instance and 20 samples per explanation.

## Remaining

The original paper's exact human rationale files, BERT classifiers, and paid Claude/GPT/Gemini generation setup were not available. A higher milestone would require acquiring or recreating larger public rationale datasets and using an open local infill model or verified released code.

The current reproduction is at `core_claim_plus`. Further work toward higher milestones would require replacing the compact tracked benchmark with larger public rationale datasets and running a local open-weight infill model or a verified upstream release.

## Issues

The markdown and PDF mention an open-source Python package but do not expose a usable URL. A string search found no repository or package link.

## Deviations from Paper

The paper used BERT-base classifiers on CoLA, SST-2, and HateXplain with 150 curated human-annotated test instances. This reproduction uses a compact tracked substitute benchmark with the same task families, token-rationale evaluation contract, and black-box classifier interface because the exact curated annotations were unavailable.

The paper used paid LLM APIs for infilling. This reproduction uses a local deterministic infiller to preserve the paper's computation pattern without paid API calls or compute-node internet. This is a resource substitution, not an algorithm substitution: the single-mask/single-sample protocol, neutral and boundary infill split, anchor preservation, hybrid kernel, and weighted surrogate are implemented.
