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
- Table 3 reports locality-kernel ablations for hybrid, BoW-only, and embedding-only proximity.
