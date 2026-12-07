# Research Direction

## Research Problem

Black-box local explanation for text classifiers: with a small query budget, collect evidence from the classifier so that the fitted local surrogate ranks the words humans consider responsible for the decision above the rest.

## Core Contribution

The paper's lever is the neighbourhood: which hypotheses (token masks) are tested, how the perturbed texts realising them are written, and how they are weighted. The paper's argument is that perturbed texts should stay natural rather than become broken fragments, so that the classifier's answers on them are trustworthy evidence.

## Approach Scope

In scope:
- mask design and adaptive (sequential) query selection;
- how the perturbed texts are generated (any local model or rule);
- proximity weighting;
- the surrogate's target (probability or logit) and ridge strength.

The surrogate itself is fitted by the evaluator.

## Measured headroom (hidden test)

- A stronger infiller (14B) scores +0.035 rank over the reference.
- Ridge alpha 3 scores +0.023.
- A logit target scores +0.009.
- Unlimited queries (1000-sample LIME, not allowed) score +0.139, so the information is there; the problem is extracting it in 20 queries.

## Out of Bounds

- Reaching the classifiers outside the oracle, or using stand-in classifiers for private search.
- Using rationale data.
- Misdescribing masks.
- Editing `eval/`.
