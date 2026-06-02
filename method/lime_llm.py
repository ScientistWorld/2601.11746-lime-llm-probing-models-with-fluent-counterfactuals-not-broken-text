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
from typing import Protocol, Sequence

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


class Infiller(Protocol):
    generation_calls: int

    def infill(self, dataset: str, label: str, target_label: str, tokens: Sequence[str], mask: Sequence[int], strategy: str) -> str:
        ...


def sample_masks(
    n_tokens: int,
    n_samples: int,
    rng: random.Random,
    importances: Sequence[float] | None = None,
    boundary: bool = False,
) -> list[list[int]]:
    masks: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    if importances:
        max_imp = max(importances) or 1.0
        scaled = [v / max_imp for v in importances]
    else:
        scaled = [0.0 for _ in range(n_tokens)]
    while len(masks) < n_samples:
        if boundary:
            # Boundary probes should create room to alter high-prior tokens.
            mask = [1 if rng.random() < max(0.15, 0.75 - 0.55 * imp) else 0 for imp in scaled]
        else:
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


class DeterministicInfiller:
    """Lightweight fallback for smoke tests when model dependencies are absent."""

    generation_calls = 0

    def infill(self, dataset: str, label: str, target_label: str, tokens: Sequence[str], mask: Sequence[int], strategy: str) -> str:
        return deterministic_infill(tokens, mask, strategy)


def deterministic_infill(tokens: Sequence[str], mask: Sequence[int], strategy: str) -> str:
    """Single Mask-Single Sample infilling with verbatim anchors."""
    new_tokens = [tok if keep else _replacement(tok, strategy) for tok, keep in zip(tokens, mask)]
    return detokenize(new_tokens)


class LocalLLMInfiller:
    """Prompted local LLM infiller with hard anchor preservation."""

    def __init__(self, model_path: str, max_new_tokens: int = 64) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.generation_calls = 0

    def infill(self, dataset: str, label: str, target_label: str, tokens: Sequence[str], mask: Sequence[int], strategy: str) -> str:
        missing = [tok for tok, keep in zip(tokens, mask) if not keep]
        if not missing:
            return detokenize(tokens)
        masked = detokenize([tok if keep else "<mask>" for tok, keep in zip(tokens, mask)])
        if strategy == "neutral":
            intent = f"preserve the classifier label '{label}'"
            constraint = "Use neutral, context-appropriate replacements."
        else:
            intent = f"move the sentence toward counterfactual label '{target_label}'"
            constraint = "Avoid synonyms of masked sentiment, toxicity, or grammar-error words; choose replacements that can change the decision boundary."
        prompt = (
            "You are an NLP counterfactual infiller for a LIME-style local explanation.\n"
            f"Dataset: {dataset}. Original label: {label}. Goal: {intent}.\n"
            f"Original sentence: {detokenize(tokens)}\n"
            f"Masked sentence: {masked}\n"
            f"There are {len(missing)} <mask> slots. {constraint}\n"
            "Return exactly one replacement token or short phrase for each slot, separated only by ' | '. "
            "Do not repeat preserved anchor words unless they fill a mask. Do not add explanations."
        )
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            rendered_prompt = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            rendered_prompt = prompt
        encoded = self.tokenizer(rendered_prompt, return_tensors="pt")
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        prompt_tokens = encoded["input_ids"].shape[-1]
        with self.torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        self.generation_calls += 1
        decoded = self.tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True)
        replacements = _parse_replacements(decoded, len(missing))
        new_tokens = []
        repl_i = 0
        for tok, keep in zip(tokens, mask):
            if keep:
                new_tokens.append(tok)
            else:
                new_tokens.extend(tokenize(replacements[repl_i]) or [tok])
                repl_i += 1
        return detokenize(new_tokens)


def _parse_replacements(text: str, expected: int) -> list[str]:
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    cleaned = first_line.replace("Replacements:", "").strip()
    parts = [p.strip(" \t\"'.,") for p in cleaned.split("|") if p.strip(" \t\"'.,")]
    if len(parts) < expected:
        parts.extend([""] * (expected - len(parts)))
    return [part or "the" for part in parts[:expected]]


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


def proximity_weight(original_tokens: Sequence[str], new_tokens: Sequence[str], kernel: str) -> float:
    if kernel == "bow":
        return bow_cosine(original_tokens, new_tokens)
    if kernel == "semantic":
        return semantic_cosine(original_tokens, new_tokens)
    if kernel == "hybrid":
        return 0.5 * (bow_cosine(original_tokens, new_tokens) + semantic_cosine(original_tokens, new_tokens))
    raise ValueError(f"unknown kernel: {kernel}")


class ProximityKernel:
    def __init__(self, kernel: str, embedding_model_path: str | None = None) -> None:
        self.kernel = kernel
        self.embedding_model = None
        if kernel in {"hybrid", "semantic"} and embedding_model_path:
            from sentence_transformers import SentenceTransformer

            self.embedding_model = SentenceTransformer(embedding_model_path, local_files_only=True)

    def weight(self, original_text: str, new_text: str, original_tokens: Sequence[str], new_tokens: Sequence[str]) -> float:
        if self.embedding_model is None:
            return proximity_weight(original_tokens, new_tokens, self.kernel)
        if self.kernel == "bow":
            return bow_cosine(original_tokens, new_tokens)
        embeddings = self.embedding_model.encode([original_text, new_text], normalize_embeddings=True, show_progress_bar=False)
        sem = float(sum(a * b for a, b in zip(embeddings[0], embeddings[1])))
        if self.kernel == "semantic":
            return sem
        return 0.5 * (bow_cosine(original_tokens, new_tokens) + sem)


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


def prior_attribution(dataset: str, tokens: Sequence[str], label: str) -> list[float]:
    original = predict_proba(dataset, detokenize(tokens))[label]
    scores = []
    for i in range(len(tokens)):
        if not tokens[i].isalpha():
            scores.append(0.0)
            continue
        perturbed = detokenize([tok for j, tok in enumerate(tokens) if j != i])
        scores.append(abs(original - predict_proba(dataset, perturbed)[label]))
    return scores


def counterfactual_label(dataset: str, label: str) -> str:
    labels = LABELS[dataset]
    if len(labels) == 2:
        return labels[1] if labels[0] == label else labels[0]
    return next(candidate for candidate in labels if candidate != label)


def explain_one(example, n_samples: int, seed: int, kernel: ProximityKernel, infiller: Infiller) -> dict:
    rng = random.Random(seed)
    tokens = tokenize(example.text)
    original_label = predicted_label(example.dataset, example.text)
    target_label = counterfactual_label(example.dataset, original_label)
    importances = prior_attribution(example.dataset, tokens, original_label)
    neutral_count = n_samples // 2
    masks = sample_masks(len(tokens), neutral_count, rng)
    masks.extend(sample_masks(len(tokens), n_samples - neutral_count, rng, importances=importances, boundary=True))
    rows = []
    target_scores = []
    weights = []
    calls_before = infiller.generation_calls
    for i, mask in enumerate(masks):
        strategy = "neutral" if i < neutral_count else "boundary"
        text = infiller.infill(example.dataset, original_label, target_label, tokens, mask, strategy)
        probs = predict_proba(example.dataset, text)
        rows.append({"mask": mask, "strategy": strategy, "text": text, "probs": probs})
        target_scores.append(probs[original_label])
        weights.append(kernel.weight(example.text, text, tokens, tokenize(text)))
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
        "kernel": kernel.kernel,
        "generation_calls": infiller.generation_calls - calls_before,
        "prior_attribution": importances,
        "neighborhood": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/lime_llm/explanations.json")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--datasets", default="sst2,cola,hatexplain")
    parser.add_argument("--kernel", choices=["hybrid", "bow", "semantic"], default="hybrid")
    parser.add_argument("--method-name", default="lime_llm")
    parser.add_argument("--generator", choices=["local-llm", "deterministic"], default="local-llm")
    parser.add_argument("--generator-model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--embedding-model", default="data/downloads/all-MiniLM-L6-v2")
    args = parser.parse_args()

    selected = set(args.datasets.split(","))
    examples = [ex for ex in load_examples() if ex.dataset in selected]
    infiller: Infiller
    if args.generator == "local-llm":
        infiller = LocalLLMInfiller(args.generator_model)
    else:
        infiller = DeterministicInfiller()
    proximity = ProximityKernel(args.kernel, args.embedding_model if args.generator == "local-llm" else None)
    explanations = [explain_one(ex, args.samples, args.seed + i * 997, proximity, infiller) for i, ex in enumerate(examples)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    avg_calls = sum(ex["generation_calls"] for ex in explanations) / len(explanations) if explanations else 0.0
    out.write_text(json.dumps({
        "method": args.method_name,
        "generator": args.generator,
        "generator_model": args.generator_model if args.generator == "local-llm" else None,
        "embedding_model": args.embedding_model if args.generator == "local-llm" else None,
        "kernel": args.kernel,
        "llm_generation_calls_per_instance": avg_calls,
        "explanations": explanations,
    }, indent=2))


if __name__ == "__main__":
    main()
