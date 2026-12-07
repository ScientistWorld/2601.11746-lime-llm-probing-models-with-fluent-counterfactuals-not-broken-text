# Paper's Method (reference implementation: `method/lime_llm.py`)

## Key Contribution

LIME-LLM replaces the deletion perturbations of text LIME with controlled, fluent perturbations written by an LLM. It keeps a strict one-to-one link between a binary token hypothesis and the text that realises it.

## Approach (per instance, N = 20 samples)

1. **Single Mask – Single Sample.** Sample N unique binary masks over the word tokens; punctuation and placeholders stay fixed. For each mask the LLM writes exactly one text:
   - tokens with mask 1 are copied verbatim (anchors);
   - masked slots are infilled. Empty or copied fills are re-prompted up to twice.
2. **Neutral / boundary infill.**
   - Half the samples use neutral infill, which keeps the predicted label.
   - Half use boundary infill, which pushes toward a counterfactual label and forbids the removed words and their synonyms.
   - Boundary masks preferentially mask tokens with a high prior importance ("intelligent masking"). The prior is the LLM's guess of the label-bearing words.
3. **Hybrid proximity kernel.** Each sample's weight is 0.5 × (bag-of-words cosine + sentence-embedding cosine) to the original. The embedder is all-mpnet-base-v2.
4. **Surrogate (Eq. 4).** Weighted ridge regression of the black-box probability for the predicted class on the masks. In this gym the evaluator performs this step from the method's masks, weights and the oracle's answers.

Reference settings:
- Qwen2.5-7B-Instruct infiller, greedy decoding (the paper uses Claude Sonnet 4.5);
- all-mpnet-base-v2 kernel;
- ridge alpha 1 on probabilities;
- seeds fixed per instance by the evaluator.

The method also sends BoW-only and embedding-only weights as unranked kernel variants.

## Main Claims

- **Primary:** at the same 20-sample budget, LIME-LLM's attributions align better with human rationales than standard (deletion) LIME on sentiment, toxicity and syntax (Table 2).
- **Secondary:**
  - the gains are not specific to one LLM backbone (Table 3);
  - the hybrid kernel is the best weighting (Table 3);
  - one batched LLM call and 20 samples per instance suffice (Table 6).
