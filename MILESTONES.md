# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 00:52] - core_claim
- Implemented and validated the paper's LIME-LLM computation on a compact tracked benchmark: unique binary masks, one controlled infill per mask, neutral/boundary strategies, anchor preservation, black-box scoring, hybrid lexical/semantic locality, and weighted linear surrogate attribution.
- Scored the proposed method against deletion LIME on SST-2, HateXplain, and CoLA-style rationale tasks.
- Reproduced the core claim on the scaled benchmark: LIME-LLM improves ROC-AUC over deletion LIME on all three task families while keeping the paper's compact generation budget of one batched generation call and 20 samples per explanation.
