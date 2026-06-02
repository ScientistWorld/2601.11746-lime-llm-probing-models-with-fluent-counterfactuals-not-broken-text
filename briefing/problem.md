# Problem Definition

## Research Question

How can a black-box text classifier be explained locally with token-level attributions that align with human rationales, while avoiding misleading evidence from unnatural perturbed inputs?

## Why It Matters

Text classifiers are often deployed for sentiment, moderation, and linguistic judgments where users need to know which words drove a decision. If the local evidence used to build explanations is unlike real text, the explanation can be unstable or unfaithful even when the model prediction is correct.

## Success Criteria

A successful system assigns higher attribution scores to human-rationale tokens than to irrelevant tokens, works with black-box probability queries, and keeps the explanation process within a fixed generation/query budget.
