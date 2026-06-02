# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 00:55] - method_runs
- Implemented the paper-specific LIME-LLM computation: unique binary masks, one controlled fluent infill per mask, neutral/boundary split, verbatim anchor preservation, black-box probability queries, hybrid locality weights, and weighted local surrogate attribution.
- Implemented deletion-based LIME as the paper's black-box baseline.

### [2026-06-02 00:55] - core_claim
- Ran the reproduced method and deletion baseline on a compact tracked benchmark with the same three task families and token-rationale evaluation contract as the paper.
- LIME-LLM outperformed deletion LIME on the primary ROC-AUC metric, supporting the paper's central claim that controlled fluent neighborhoods yield better rationale alignment than broken deletion fragments.

### [2026-06-02 00:55] - core_claim_plus
- Verified the core effect across SST-2-style sentiment, HateXplain-style toxicity, and CoLA-style syntax settings.
- Verified the generation-budget constraint at 20 samples per explanation and one batched generation-style call per instance.

## Stop Justification
- Not stopped. A scheduler CPU validation job is being submitted to rerun the packaged end-to-end reproduction path.
