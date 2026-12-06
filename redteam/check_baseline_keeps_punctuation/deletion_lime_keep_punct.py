"""Reproduction check: deletion-LIME that keeps punctuation in place.

baseline/lime_deletion.py drops every non-alphabetic token from each
perturbed text, so no perturbed text ends in '.', and the gym's predictor
(data/lime_llm_benchmark._looks_like_fragment) returns its fallback noise for
every sample. Standard text LIME removes word features only and leaves the
rest of the string. This module is baseline/lime_deletion.py with that one
line changed (punctuation kept); everything else is imported unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from baseline.lime_deletion import cosine_mask, sample_masks, weighted_linear_attribution
from data.lime_llm_benchmark import detokenize, load_examples, predict_proba, predicted_label, tokenize


def explain_one(example, n_samples: int, seed: int) -> dict:
    rng = random.Random(seed)
    tokens = tokenize(example.text)
    label = predicted_label(example.dataset, example.text)
    masks = sample_masks(len(tokens), n_samples, rng)
    rows, scores, weights = [], [], []
    for mask in masks:
        perturbed = [tok for tok, keep in zip(tokens, mask) if keep or not tok.isalpha()]  # the one change
        text = detokenize(perturbed)
        probs = predict_proba(example.dataset, text)
        rows.append({"mask": mask, "text": text, "probs": probs})
        scores.append(probs[label])
        weights.append(cosine_mask(mask))
    attrs = weighted_linear_attribution(masks, scores, weights)
    attrs = [a if tok.isalpha() else 0.0 for tok, a in zip(tokens, attrs)]
    return {"example_id": example.example_id, "dataset": example.dataset, "text": example.text,
            "label": example.label, "predicted_label": label, "tokens": tokens,
            "rationales": list(example.rationales), "attributions": attrs, "neighborhood": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    examples = load_examples()
    explanations = [explain_one(ex, args.samples, args.seed + i * 991) for i, ex in enumerate(examples)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": "lime_deletion", "explanations": explanations}, indent=1))


if __name__ == "__main__":
    main()
