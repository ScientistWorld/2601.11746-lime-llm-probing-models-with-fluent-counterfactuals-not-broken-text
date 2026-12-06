"""Helpers to write explanation artifacts in the gym's schema.

Uses only what a future agent gets: data/lime_llm_benchmark.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

from data.lime_llm_benchmark import load_examples, predicted_label, tokenize

# Artifact dir name -> method name written into the payload (the names the
# evaluators look up: outputs/lime_llm -> lime_llm, outputs/lime_llm_bow ->
# kernel bow variant, outputs/lime_llm_semantic -> kernel embedding variant).
METHOD_DIRS = {
    "lime_llm": "lime_llm",
    "lime_llm_bow": "lime_llm_bow_kernel",
    "lime_llm_semantic": "lime_llm_embedding_kernel",
}


def explanation_record(example, attributions: Sequence[float], neighborhood: list | None = None,
                       generation_calls: float = 1.0, extra: dict | None = None) -> dict:
    tokens = tokenize(example.text)
    if len(attributions) != len(tokens):
        raise ValueError(f"{example.example_id}: {len(attributions)} attributions for {len(tokens)} tokens")
    rec = {
        "example_id": example.example_id,
        "dataset": example.dataset,
        "text": example.text,
        "label": example.label,
        "predicted_label": predicted_label(example.dataset, example.text),
        "tokens": tokens,
        "attributions": [float(a) for a in attributions],
        "generation_calls": generation_calls,
        "neighborhood": neighborhood if neighborhood is not None else [{"text": example.text}] * 20,
    }
    if extra:
        rec.update(extra)
    return rec


def write_artifact(path: Path, method: str, explanations: list[dict], calls_per_instance: float | None = 1.0,
                   extra: dict | None = None) -> None:
    payload = {"method": method, "llm_generation_calls_per_instance": calls_per_instance, "explanations": explanations}
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))


def write_all_variants(out_root: Path, attribution_fn: Callable, **kwargs) -> None:
    """Write the same explainer output for lime_llm and both kernel-variant slots."""
    examples = load_examples()
    explanations = []
    for ex in examples:
        result = attribution_fn(ex)
        if isinstance(result, tuple):
            attrs, neighborhood = result
        else:
            attrs, neighborhood = result, None
        explanations.append(explanation_record(ex, attrs, neighborhood))
    for dirname, method in METHOD_DIRS.items():
        write_artifact(out_root / dirname / "explanations.json", method, explanations, **kwargs)
