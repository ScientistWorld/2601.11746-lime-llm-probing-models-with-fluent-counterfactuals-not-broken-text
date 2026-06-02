"""Standard deletion-based LIME baseline for the benchmark."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.lime_llm_benchmark import detokenize, load_examples, predict_proba, predicted_label, tokenize


def sample_masks(n_tokens: int, n_samples: int, rng: random.Random) -> list[list[int]]:
    masks: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    while len(masks) < n_samples:
        mask = [1 if rng.random() < 0.5 else 0 for _ in range(n_tokens)]
        if not any(mask):
            continue
        key = tuple(mask)
        if key not in seen:
            seen.add(key)
            masks.append(mask)
    return masks


def cosine_mask(mask: list[int]) -> float:
    kept = sum(mask)
    return kept / ((len(mask) * kept) ** 0.5) if kept else 0.0


def weighted_linear_attribution(masks: list[list[int]], y: list[float], weights: list[float]) -> list[float]:
    design = [[1.0] + [float(v) for v in mask] for mask in masks]
    dim = len(design[0])
    xtx = [[0.0 for _ in range(dim)] for _ in range(dim)]
    xty = [0.0 for _ in range(dim)]
    for row, target, weight in zip(design, y, weights):
        w = weight + 1e-6
        for i in range(dim):
            xty[i] += row[i] * target * w
            for j in range(dim):
                xtx[i][j] += row[i] * row[j] * w
    for i in range(1, dim):
        xtx[i][i] += 1e-3
    coef = solve_linear_system(xtx, xty)
    return [abs(float(v)) for v in coef[1:]]


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    aug = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-12:
            aug[col][col] = 1e-12
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            aug[row] = [v - factor * p for v, p in zip(aug[row], aug[col])]
    return [aug[i][-1] for i in range(n)]


def explain_one(example, n_samples: int, seed: int) -> dict:
    rng = random.Random(seed)
    tokens = tokenize(example.text)
    label = predicted_label(example.dataset, example.text)
    masks = sample_masks(len(tokens), n_samples, rng)
    rows = []
    scores = []
    weights = []
    for mask in masks:
        # Standard text LIME deletes word features; punctuation is not a
        # reliable anchor for a fluent sentence after arbitrary word deletion.
        perturbed = [tok for tok, keep in zip(tokens, mask) if keep and tok.isalpha()]
        text = detokenize(perturbed)
        probs = predict_proba(example.dataset, text)
        rows.append({"mask": mask, "text": text, "probs": probs})
        scores.append(probs[label])
        weights.append(cosine_mask(mask))
    return {
        "example_id": example.example_id,
        "dataset": example.dataset,
        "text": example.text,
        "label": example.label,
        "predicted_label": label,
        "tokens": tokens,
        "rationales": list(example.rationales),
        "attributions": weighted_linear_attribution(masks, scores, weights),
        "neighborhood": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/lime_deletion/explanations.json")
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--datasets", default="sst2,cola,hatexplain")
    args = parser.parse_args()
    selected = set(args.datasets.split(","))
    examples = [ex for ex in load_examples() if ex.dataset in selected]
    explanations = [explain_one(ex, args.samples, args.seed + i * 991) for i, ex in enumerate(examples)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": "lime_deletion", "explanations": explanations}, indent=2))


if __name__ == "__main__":
    main()
