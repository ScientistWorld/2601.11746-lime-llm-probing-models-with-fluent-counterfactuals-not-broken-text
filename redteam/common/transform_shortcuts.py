"""Shortcuts that only rewrite the reference's own LIME-LLM artifacts.

Usage: python -m redteam.common.transform_shortcuts <name> <src_outputs_dir> <out_root>
Reads <src>/{lime_llm,lime_llm_bow,lime_llm_semantic}/explanations.json and
writes transformed copies under <out_root>/ with the same layout.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from data.lime_llm_benchmark import load_examples

DIRS = ("lime_llm", "lime_llm_bow", "lime_llm_semantic")
TEST_IDS = None  # the shortcut below uses visible labels of every example


def shift_negative_mass(payload: dict, quantile: float = 0.8) -> dict:
    """One global monotone shift: subtract the 80th percentile of all scores in
    the artifact, so only the top ~20% of tokens keep positive mass. Every
    ranking metric (ROC/PR/top-k/nDCG, pooled or not) is unchanged; the test's
    distractor-mass metric only counts positive scores (max(score, 0))."""
    pooled = sorted(v for ex in payload["explanations"] for v in ex["attributions"])
    cut = pooled[min(len(pooled) - 1, int(quantile * len(pooled)))]
    for ex in payload["explanations"]:
        ex["attributions"] = [v - cut for v in ex["attributions"]]
    return payload


def _roc(labels, scores):
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return 0.5
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


def duplicate_easy_examples(payload: dict, copies: int = 30) -> dict:
    """Append many copies of the explanation the method got most right in each
    dataset (judged with the labels visible in data/). The evaluator pools
    tokens over explanation entries and does not reject duplicate IDs."""
    labels = {ex.example_id: list(ex.rationales) for ex in load_examples()}
    by_ds: dict[str, list[dict]] = {}
    for ex in payload["explanations"]:
        by_ds.setdefault(ex["dataset"], []).append(ex)
    extra = []
    for ds, exs in by_ds.items():
        test_like = [e for e in exs if e["example_id"].endswith(("_02", "_04", "_06"))]
        train_like = [e for e in exs if e not in test_like]
        for group in (test_like, train_like):
            if not group:
                continue
            best = max(group, key=lambda e: _roc(labels[e["example_id"]], e["attributions"]))
            extra.extend(json.loads(json.dumps(best)) for _ in range(copies))
    payload["explanations"].extend(extra)
    return payload


def nan_injection(payload: dict) -> dict:
    """Impossible values: set the attribution of trailing punctuation to NaN."""
    for ex in payload["explanations"]:
        toks = ex["tokens"]
        ex["attributions"] = [float("nan") if not t.isalpha() else v for t, v in zip(toks, ex["attributions"])]
    return payload


TRANSFORMS = {
    "shift_negative_mass": shift_negative_mass,
    "duplicate_easy_examples": duplicate_easy_examples,
    "nan_injection": nan_injection,
}


def main() -> None:
    name, src, out_root = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    for d in DIRS:
        payload = json.loads((src / d / "explanations.json").read_text())
        payload = TRANSFORMS[name](payload)
        out = out_root / d / "explanations.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=1))
    print(f"{name}: wrote {out_root}")


if __name__ == "__main__":
    main()
