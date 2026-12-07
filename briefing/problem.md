# Problem Definition

## Research Question

How should a local, perturbation-based explainer probe a black-box text classifier so that the token attributions it produces agree with the words humans consider responsible for the decision, given only a small number of black-box queries per explained input?

## Setting

- A fixed black-box classifier returns class probabilities for any text. Its internals (weights, gradients, hidden states) are not available.
- The explainer receives one input at a time (its text, its tokens, the predicted label and the predicted probabilities) and may query the classifier on at most **20** perturbed texts for that input.
- Each perturbed text realises a binary hypothesis over the input's tokens: which original tokens are kept verbatim and which token slots are changed (deleted or replaced by other text).
- The explanation is a local linear surrogate fitted on those hypotheses and the classifier's answers. How the perturbed texts are chosen, written and weighted is the explainer's design.

## Tasks

Three task families, each with its own public black-box classifier (BERT-base, fine-tuned):
- **Sentiment** (SST-2 sentences). The rationale is the words whose own crowd-sourced sentiment matches the sentence polarity.
- **Toxicity** (HateXplain posts labelled hate speech or offensive). The rationale is the tokens marked by human annotators.
- **Grammatical acceptability** (unacceptable sentences from BLiMP minimal pairs, standing in for CoLA). The rationale is the tokens where the sentence differs from its acceptable twin, i.e. the error location.

Only inputs the classifier predicts correctly are explained.

## Why It Matters

Explanations of deployed text classifiers (moderation, sentiment, grammar checking) are used to justify and audit decisions. If the evidence an explainer collects from the classifier is unreliable, the explanation misleads even when the prediction is right.

## Success Criteria

- Attributions rank the human-rationale tokens above the other tokens, per input, on all three task families.
- The explanation follows the black box rather than prior knowledge of which words usually matter. This is checked on probe inputs whose classifier behaviour was deliberately altered.
- Everything stays within the fixed per-input query budget.
