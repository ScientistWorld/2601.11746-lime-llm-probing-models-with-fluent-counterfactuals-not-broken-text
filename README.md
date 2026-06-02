# Overview

- **Paper ID:** 2601.11746
- **Title:** LIME-LLM: Probing Models with Fluent Counterfactuals, Not Broken Text
- **Domain:** NLP Explainability
- **TL;DR:** The paper improves black-box local text explanations by replacing deletion fragments with controlled fluent counterfactual neighborhoods.

## Short Summary

LIME-LLM targets a weakness of text LIME: deleting random tokens creates unnatural fragments that can make black-box classifier responses unreliable. The method samples binary token masks, generates one fluent infill per mask while preserving anchor tokens, and fits a weighted local linear surrogate. The paper evaluates token attributions against human rationales on SST-2, HateXplain, and CoLA. It reports higher ROC-AUC than standard LIME on all three datasets while using 20 generated samples per explanation.

## Key Results

- Table 2 reports LIME-LLM ROC-AUC of 0.681 on SST-2, 0.627 on HateXplain, and 0.598 on CoLA.
- Standard LIME reports ROC-AUC of 0.510, 0.336, and 0.255 on the same tasks.
- Table 6 reports one batched LLM call per instance for LIME-LLM versus 3,550 total calls for LLiMe on the 150-instance evaluation.

---

# Problem Definition

## Research Question

How can a black-box text classifier be explained locally with token-level attributions that align with human rationales, while avoiding misleading evidence from unnatural perturbed inputs?

## Why It Matters

Text classifiers are often deployed for sentiment, moderation, and linguistic judgments where users need to know which words drove a decision. If the local evidence used to build explanations is unlike real text, the explanation can be unstable or unfaithful even when the model prediction is correct.

## Success Criteria

A successful system assigns higher attribution scores to human-rationale tokens than to irrelevant tokens, works with black-box probability queries, and keeps the explanation process within a fixed generation/query budget.

---

# Paper's Method

## Key Contribution

LIME-LLM replaces deletion-noise neighborhoods in text LIME with controlled fluent perturbations generated from fixed binary token masks.

## Approach

For each instance, the method samples unique binary masks over tokens. For every mask it generates exactly one text sample: tokens with mask value 1 are preserved verbatim as anchors, and tokens with mask value 0 are infilled. Half of the samples use label-preserving neutral infill and half use boundary infill intended to move the black-box classifier toward a counterfactual class.

The black-box classifier is queried on the generated neighborhood. A weighted linear surrogate is then fit over the binary masks to approximate the classifier's local probability surface. Sample weights use a hybrid proximity kernel: the average of lexical overlap and semantic similarity. The surrogate coefficients become token attributions.

## Main Claims

The primary claim is that controlled fluent neighborhoods produce token attributions that align better with human rationales than deletion-based LIME across sentiment, toxicity, and syntax tasks.

Secondary claims are that the single-mask/single-sample protocol outperforms unconstrained LLM paraphrasing, the method remains black-box, and good performance is achieved with a small generation budget of 20 samples per explanation and one batched LLM call per instance.

---

# Evaluation

## Metrics

The primary metric is token-level ROC-AUC between attribution scores and binary rationale labels. Higher ROC-AUC means rationale tokens are ranked above non-rationale tokens more often.

The secondary benefit metric is token-level PR-AUC. Higher PR-AUC rewards precise recovery of sparse rationale spans.

The generation-budget constraint is measured by LLM API calls per instance and samples per explanation. Lower is better; methods should not improve rationale alignment only by spending many more generation calls.

## Baselines and Targets

Reference targets come from the paper's Table 2 for SST-2, HateXplain, and CoLA rationale alignment. The standard black-box baseline is deletion-based LIME. The paper also reports Partition SHAP, Integrated Gradients, and LLiMe as comparison points.

## Evaluation Protocol

Run the method to write explanation artifacts containing tokens, binary rationale labels, and attribution scores. Then run `bash scripts/evaluate.sh`, which reads those artifacts and writes `scoring/scores.json`. Evaluation code must not import method code.

The paper evaluates 50 instances each from SST-2, HateXplain, and CoLA under a correctness filter. This reproduction uses a compact tracked substitute benchmark with the same task types and token-rationale scoring contract.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 00:52] - core_claim
- Implemented and validated the paper's LIME-LLM computation on a compact tracked benchmark: unique binary masks, one controlled infill per mask, neutral/boundary strategies, anchor preservation, black-box scoring, hybrid lexical/semantic locality, and weighted linear surrogate attribution.
- Scored the proposed method against deletion LIME on SST-2, HateXplain, and CoLA-style rationale tasks.
- Reproduced the core claim on the scaled benchmark: LIME-LLM improves ROC-AUC over deletion LIME on all three task families while keeping the paper's compact generation budget of one batched generation call and 20 samples per explanation.

### [2026-06-02 00:53] - core_claim
- Audited the reset workspace and reran `bash scripts/reproduce.sh && python validate.py --compare`.
- Confirmed that `eval/` reads method and baseline artifacts independently, scores are regenerated from outputs, and import-separation checks pass.
- Restored `core_claim` after audit because the scaled reproduction still supports the paper's central claim against deletion LIME on all three benchmark families plus the generation-efficiency constraint.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
