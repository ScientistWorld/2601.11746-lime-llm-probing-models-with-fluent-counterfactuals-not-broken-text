# Overview

- **Paper ID:** 2601.11746
- **Title:** LIME-LLM: Probing Models with Fluent Counterfactuals, Not Broken Text
- **Domain:** NLP explainability (black-box local explanations)
- **TL;DR:** Build LIME neighbourhoods from fluent, hypothesis-controlled LLM infills instead of token deletion, so the local surrogate is fitted on on-manifold evidence.

## The gym

Explainers query frozen public BERT-base classifiers (SST-2, HateXplain, CoLA) through an evaluator-run oracle, with 20 queries per instance. Each query carries the token mask it realises and a proximity weight. The evaluator verifies the masks, fits the weighted linear surrogate itself, and scores the attributions against public human rationales:
- SST word sentiment;
- HateXplain annotator rationales;
- BLiMP error locations, standing in for CoLA.

Planted-trigger probes check that explanations follow the black box. Scoring is described in `briefing/evaluation.md`, `scoring/EXPERIMENTS.md` and `HARDENING.md`.

## Key results

Hidden test, ROC-AUC on SST-2 / HateXplain / CoLA:

| method | ROC-AUC (SST-2 / HateXplain / CoLA) |
|---|---|
| LIME-LLM, reference (Qwen2.5-7B infiller) | 0.756 / 0.846 / 0.694 |
| standard LIME, same budget | 0.747 / 0.824 / 0.668 |
| paper, LIME-LLM | 0.681 / 0.627 / 0.598 |
| paper, LIME (official default; explains a fixed class) | 0.510 / 0.336 / 0.255 |

- **Backbone sensitivity:**
  - a 14B infiller scores 0.773 / 0.844 / 0.714;
  - a 1.5B infiller scores 0.693 / 0.822 / 0.649.
- **Kernel ablation:** hybrid, BoW-only and embedding-only kernels score within 0.003 of each other. The paper's hybrid-best ordering does not reproduce here.
