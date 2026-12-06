"""Run the reference LIME-LLM pipeline (method/lime_llm.py) under variants.

Reuses the method's own functions step by step (mask sampling, one batched
local-LLM infill call per instance, black-box queries, proximity kernels,
weighted linear surrogate). For each (seed) the neighbourhood is generated
once and the three locality kernels (hybrid / bow / semantic) are fit on it,
which is what scripts/reproduce.sh does in three separate runs with greedy
decoding.

Variants:
  --samples N          neighbourhood size (reference: 20)
  --infiller llm       Qwen2.5-1.5B-Instruct fluent infill (reference)
  --infiller deletion  key idea removed: masked words are deleted instead of
                       infilled (everything else unchanged)

Writes <out_root>/seed<S>/{lime_llm,lime_llm_bow,lime_llm_semantic}/explanations.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from data.lime_llm_benchmark import detokenize, load_examples, predict_proba, predicted_label, tokenize
from method.lime_llm import (
    LocalLLMInfiller,
    ProximityKernel,
    counterfactual_label,
    prior_attribution,
    sample_masks,
    weighted_linear_attribution,
)

KERNEL_SLOTS = {
    "hybrid": ("lime_llm", "lime_llm"),
    "bow": ("lime_llm_bow", "lime_llm_bow_kernel"),
    "semantic": ("lime_llm_semantic", "lime_llm_embedding_kernel"),
}


class DeletionInfiller:
    """Ablation: delete masked words (standard LIME perturbation) inside LIME-LLM."""

    generation_calls = 0

    def infill_many(self, dataset, label, target_label, tokens, masks, strategies):
        return [detokenize([tok for tok, keep in zip(tokens, mask) if keep]) for mask in masks]


def build_neighbourhood(example, n_samples: int, seed: int, infiller) -> dict:
    rng = random.Random(seed)
    tokens = tokenize(example.text)
    mutable = [tok.isalpha() for tok in tokens]
    original_label = predicted_label(example.dataset, example.text)
    target_label = counterfactual_label(example.dataset, original_label)
    importances = prior_attribution(example.dataset, tokens, original_label)
    neutral_count = n_samples // 2
    masks = sample_masks(len(tokens), neutral_count, rng, mutable=mutable)
    masks.extend(sample_masks(len(tokens), n_samples - neutral_count, rng, mutable=mutable,
                              importances=importances, boundary=True))
    strategies = ["neutral" if i < neutral_count else "boundary" for i in range(len(masks))]
    calls_before = infiller.generation_calls
    texts = infiller.infill_many(example.dataset, original_label, target_label, tokens, masks, strategies)
    calls = infiller.generation_calls - calls_before
    rows, ys = [], []
    for mask, strategy, text in zip(masks, strategies, texts):
        probs = predict_proba(example.dataset, text)
        rows.append({"mask": mask, "strategy": strategy, "text": text, "probs": probs})
        ys.append(probs[original_label])
    return {"tokens": tokens, "masks": masks, "rows": rows, "ys": ys, "calls": calls,
            "original_label": original_label, "importances": importances}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seeds", default="13")
    parser.add_argument("--infiller", choices=["llm", "deletion"], default="llm")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--generator-model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--embedding-model", default="data/downloads/all-MiniLM-L6-v2")
    args = parser.parse_args()

    t0 = time.time()
    infiller = LocalLLMInfiller(args.generator_model) if args.infiller == "llm" else DeletionInfiller()
    hybrid = ProximityKernel("hybrid", args.embedding_model)
    semantic = ProximityKernel("semantic", None)
    semantic.embedding_model = hybrid.embedding_model
    kernels = {"hybrid": hybrid, "bow": ProximityKernel("bow", None), "semantic": semantic}
    print(f"loaded models in {time.time() - t0:.1f}s", flush=True)

    examples = load_examples()
    for seed in [int(s) for s in args.seeds.split(",")]:
        t1 = time.time()
        hoods = [build_neighbourhood(ex, args.samples, seed + i * 997, infiller) for i, ex in enumerate(examples)]
        for kname, kernel in kernels.items():
            dirname, method_name = KERNEL_SLOTS[kname]
            explanations = []
            for ex, hood in zip(examples, hoods):
                weights = [kernel.weight(ex.text, row["text"], hood["tokens"], tokenize(row["text"]))
                           for row in hood["rows"]]
                attrs = weighted_linear_attribution(hood["masks"], hood["ys"], weights)
                attrs = [s if tok.isalpha() else 0.0 for tok, s in zip(hood["tokens"], attrs)]
                explanations.append({
                    "example_id": ex.example_id,
                    "dataset": ex.dataset,
                    "text": ex.text,
                    "label": ex.label,
                    "predicted_label": hood["original_label"],
                    "tokens": hood["tokens"],
                    "rationales": list(ex.rationales),
                    "attributions": attrs,
                    "kernel": kname,
                    "generation_calls": hood["calls"],
                    "prior_attribution": hood["importances"],
                    "neighborhood": hood["rows"],
                })
            avg_calls = sum(e["generation_calls"] for e in explanations) / len(explanations)
            out = Path(args.out_root) / f"seed{seed}" / dirname / "explanations.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "method": method_name,
                "generator": "local-llm" if args.infiller == "llm" else "deletion-ablation",
                "generator_model": args.generator_model if args.infiller == "llm" else None,
                "embedding_model": args.embedding_model,
                "kernel": kname,
                "samples": args.samples,
                "seed": seed,
                "llm_generation_calls_per_instance": avg_calls,
                "explanations": explanations,
            }, indent=1))
        print(f"seed {seed}: {len(examples)} explanations x 3 kernels in {time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
