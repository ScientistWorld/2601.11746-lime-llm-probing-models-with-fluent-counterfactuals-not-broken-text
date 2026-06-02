# Research Direction

## Research Problem

This benchmark is about black-box local explanation for text classifiers. The central question is how to construct local evidence that produces faithful token attributions without relying on classifier internals.

## Core Contribution

The paper's contribution is improving the neighborhood construction used by perturbation-based text explainers so that the local surrogate is fit on fluent, controlled text rather than broken fragments. Scientist agents should work on this same problem: better black-box text explanation through improved local neighborhoods, weighting, and surrogate attribution.

## Approach Scope

Improvements may change mask sampling, infill control, boundary targeting, locality weighting, or surrogate fitting, as long as the method remains a black-box local explainer that outputs token-level attribution scores for the fixed input instance.

## Out Of Bounds

Training a separate model to predict rationale labels directly is out of bounds because it bypasses local explanation. Using classifier gradients or hidden states for the main black-box score is out of bounds. Changing the benchmark predictor, changing rationale labels, or adding new scored data is out of bounds for reported comparisons.
