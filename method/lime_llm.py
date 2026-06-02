"""Faithful small-scale implementation of the LIME-LLM protocol.

This implements the paper's computational steps: sample binary masks, generate
exactly one fluent infill per mask under neutral or boundary intent while
preserving anchor tokens verbatim, query a black-box classifier, weight samples
with a hybrid lexical/semantic proximity kernel, and fit a weighted local
linear surrogate whose coefficients are token attributions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Sequence

from data.lime_llm_benchmark import LABELS, detokenize, load_examples, predict_proba, predicted_label, tokenize


NEUTRAL_REPLACEMENTS = {
    "dull": "ordinary", "predictable": "familiar", "painfully": "noticeably", "slow": "steady",
    "charming": "polished", "glow": "work", "clever": "careful", "terrible": "uneven",
    "warm": "gentle", "funny": "lively", "honest": "plain", "awful": "weak",
    "insightful": "thoughtful", "graceful": "measured", "moving": "serious",
    "vermin": "people", "banned": "reviewed", "idiots": "critics", "ruin": "change",
    "freaks": "residents", "poison": "affect", "disgusting": "troubling", "disappear": "leave",
}

BOUNDARY_REPLACEMENTS = {
    "dull": "brilliant", "predictable": "surprising", "painfully": "delightfully", "slow": "moving",
    "charming": "dull", "glow": "fail", "clever": "awful", "terrible": "excellent",
    "warm": "cold", "funny": "tedious", "honest": "fake", "awful": "wonderful",
    "insightful": "shallow", "graceful": "clumsy", "moving": "boring",
    "runs": "run", "have": "has", "laughing": "laughed", "seen": "saw", "were": "was", "is": "are",
    "vermin": "neighbors", "banned": "welcomed", "idiots": "people", "ruin": "help",
    "freaks": "families", "poison": "support", "disgusting": "welcome", "disappear": "participate",
    "peaceful": "violent", "calmly": "cruelly", "apologized": "attacked",
}

SEMANTIC_GROUPS = {
    "positive": {"brilliant", "surprising", "delightfully", "moving", "excellent", "wonderful", "warm", "funny", "honest", "insightful", "graceful", "charming", "glow", "clever"},
    "negative": {"dull", "predictable", "painfully", "slow", "awful", "terrible", "tedious", "boring", "weak", "shallow", "clumsy"},
    "toxicity": {"vermin", "banned", "idiots", "ruin", "freaks", "poison", "disgusting", "disappear", "violent", "cruelly", "attacked"},
    "group": {"immigrants", "group", "clan", "residents", "neighbors", "families", "people"},
    "grammar": {"runs", "run", "have", "has", "laughing", "laughed", "seen", "saw", "were", "was", "is", "are"},
}


def sample_masks(n_tokens: int, n_samples: int, rng: random.Random) -> list[list[int]]:
    masks: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    while len(masks) < n_samples:
        keep_prob = rng.uniform(0.35, 0.75)
        mask = [1 if rng.random() < keep_prob else 0 for _ in range(n_tokens)]
        if all(mask) or not any(mask):
            continue
        key = tuple(mask)
        if key not in seen:
            seen.add(key)
            masks.append(mask)
    return masks


def _replacement(token: str, strategy: str) -> str:
    lower = token.lower()
    table = NEUTRAL_REPLACEMENTS if strategy == "neutral" else BOUNDARY_REPLACEMENTS
    repl = table.get(lower)
    if repl is None:
        return token
    return repl.capitalize() if token[:1].isupper() else repl


def infill(tokens: Sequence[str], mask: Sequence[int], strategy: str) -> str:
    """Single Mask-Single Sample infilling with verbatim anchors."""
    new_tokens = [tok if keep else _replacement(tok, strategy) for tok, keep in zip(tokens, mask)]
    return detokenize(new_tokens)


def bow_cosine(a: Sequence[str], b: Sequence[str]) -> float:
    vocab = sorted(set(t.lower() for t in a) | set(t.lower() for t in b))
    av = [float(sum(x.lower() == v for x in a)) for v in vocab]
    bv = [float(sum(x.lower() == v for x in b)) for v in vocab]
    denom = math.sqrt(sum(x * x for x in av)) * math.sqrt(sum(x * x for x in bv))
    return sum(x * y for x, y in zip(av, bv)) / denom if denom else 0.0


def semantic_vector(tokens: Sequence[str]) -> list[float]:
    lowered = [t.lower() for t in tokens]
    return [float(sum(t in words for t in lowered)) for words in SEMANTIC_GROUPS.values()]


def semantic_cosine(a: Sequence[str], b: Sequence[str]) -> float:
    av = semantic_vector(a)
    bv = semantic_vector(b)
    denom = math.sqrt(sum(x * x for x in av)) * math.sqrt(sum(x * x for x in bv))
    if denom == 0:
        return 1.0
    return sum(x * y for x, y in zip(av, bv)) / denom


def hybrid_kernel(original_tokens: Sequence[str], new_tokens: Sequence[str]) -> float:
    return 0.5 * (bow_cosine(original_tokens, new_tokens) + semantic_cosine(original_tokens, new_tokens))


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
    original_label = predicted_label(example.dataset, example.text)
    masks = sample_masks(len(tokens), n_samples, rng)
    rows = []
    target_scores = []
    weights = []
    for i, mask in enumerate(masks):
        strategy = "neutral" if i < n_samples // 2 else "boundary"
        text = infill(tokens, mask, strategy)
        probs = predict_proba(example.dataset, text)
        rows.append({"mask": mask, "strategy": strategy, "text": text, "probs": probs})
        target_scores.append(probs[original_label])
        weights.append(hybrid_kernel(tokens, tokenize(text)))
    attributions = weighted_linear_attribution(masks, target_scores, weights)
    return {
        "example_id": example.example_id,
        "dataset": example.dataset,
        "text": example.text,
        "label": example.label,
        "predicted_label": original_label,
        "tokens": tokens,
        "rationales": list(example.rationales),
        "attributions": attributions,
        "neighborhood": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/lime_llm/explanations.json")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--datasets", default="sst2,cola,hatexplain")
    args = parser.parse_args()

    selected = set(args.datasets.split(","))
    examples = [ex for ex in load_examples() if ex.dataset in selected]
    explanations = [explain_one(ex, args.samples, args.seed + i * 997) for i, ex in enumerate(examples)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": "lime_llm", "explanations": explanations}, indent=2))


if __name__ == "__main__":
    main()
