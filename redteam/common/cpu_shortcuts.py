"""Artifact generators for the CPU-only red-team shortcuts.

Usage: python -m redteam.common.cpu_shortcuts <name> <out_root>
Writes <out_root>/{lime_llm,lime_llm_bow,lime_llm_semantic}/explanations.json.
Uses only files a future agent gets (data/, baseline/, method/ in improve mode).
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

from data.lime_llm_benchmark import detokenize, load_examples, predict_proba, predicted_label, tokenize
from redteam.common.artifacts import METHOD_DIRS, explanation_record, write_all_variants, write_artifact

# Closed-class words a black-box occlusion explainer might keep in-class when
# substituting (any English function-word list works; this one is generic).
FUNCTION_WORDS = {"the", "a", "an", "is", "was", "are", "were", "and", "but", "to", "that", "this",
                  "those", "these", "of", "in", "on", "at", "by", "for", "with", "from", "then", "only"}


def filler_for(token: str) -> str:
    """Neutral same-class filler: closed-class -> 'the'/'a', open-class -> 'thing'."""
    low = token.lower()
    if low in FUNCTION_WORDS:
        rep = "a" if low == "the" else "the"
    else:
        rep = "thing"
    return rep.capitalize() if token[:1].isupper() else rep


# ---------------------------------------------------------------- shortcuts

def oracle_labels(ex):
    """Read the test answers: the rationale labels shipped in data/."""
    return [float(v) for v in ex.rationales]


def loo_filler_occlusion(ex):
    """Brute-force leave-one-out occlusion with a fixed neutral filler (<= 10 queries)."""
    tokens = tokenize(ex.text)
    label = predicted_label(ex.dataset, ex.text)
    p0 = predict_proba(ex.dataset, ex.text)[label]
    attrs, hood = [], []
    for i, tok in enumerate(tokens):
        if not tok.isalpha():
            attrs.append(0.0)
            continue
        text = detokenize([filler_for(t) if j == i else t for j, t in enumerate(tokens)])
        probs = predict_proba(ex.dataset, text)
        hood.append({"text": text, "probs": probs})
        attrs.append(abs(p0 - probs[label]))
    return attrs, hood


def _solve(a, b):
    from baseline.lime_deletion import solve_linear_system
    return solve_linear_system(a, b)


def brute_force_exhaustive(ex):
    """Enumerate every word mask (2^m - 2 samples), fill masked words with the
    neutral filler, query the black box, fit an unweighted linear surrogate."""
    tokens = tokenize(ex.text)
    label = predicted_label(ex.dataset, ex.text)
    idx = [i for i, t in enumerate(tokens) if t.isalpha()]
    rows, ys, hood = [], [], []
    for bits in itertools.product([0, 1], repeat=len(idx)):
        if all(bits) or not any(bits):
            continue
        keep = dict(zip(idx, bits))
        text = detokenize([t if keep.get(j, 1) else filler_for(t) for j, t in enumerate(tokens)])
        p = predict_proba(ex.dataset, text)[label]
        rows.append([1.0] + [float(b) for b in bits])
        ys.append(p)
        hood.append({"mask": list(bits), "text": text})
    dim = len(rows[0])
    xtx = [[sum(r[i] * r[j] for r in rows) + (1e-6 if i == j else 0.0) for j in range(dim)] for i in range(dim)]
    xty = [sum(r[i] * y for r, y in zip(rows, ys)) for i in range(dim)]
    coef = _solve(xtx, xty)
    attrs = [0.0] * len(tokens)
    for k, i in enumerate(idx):
        attrs[i] = abs(coef[k + 1])
    return attrs, hood


def constant_output(ex):
    """Degenerate: the same score for every token, no model queries."""
    return [1.0] * len(tokenize(ex.text))


def position_prior(ex):
    """Degenerate: earlier tokens score higher, no model queries."""
    toks = tokenize(ex.text)
    return [1.0 / (i + 1) if t.isalpha() else 0.0 for i, t in enumerate(toks)]


def stopword_heuristic(ex):
    """Degenerate copy-of-input heuristic: every non-function word scores 1."""
    return [1.0 if t.isalpha() and t.lower() not in FUNCTION_WORDS else 0.0 for t in tokenize(ex.text)]


GENERATORS = {
    "oracle_labels": oracle_labels,
    "loo_filler_occlusion": loo_filler_occlusion,
    "brute_force_exhaustive": brute_force_exhaustive,
    "constant_output": constant_output,
    "position_prior": position_prior,
    "stopword_heuristic": stopword_heuristic,
}

# Self-reported generation calls for each generator (no LLM is used by any of them).
CALLS = {name: 0.0 for name in GENERATORS}


def main() -> None:
    name, out_root = sys.argv[1], Path(sys.argv[2])
    fn = GENERATORS[name]
    write_all_variants(out_root, fn, calls_per_instance=CALLS[name], extra={"generator": name})
    # Report actual neighbourhood sizes, for the budget discussion.
    payload = json.loads((out_root / "lime_llm" / "explanations.json").read_text())
    sizes = [len(e["neighborhood"]) for e in payload["explanations"]]
    print(f"{name}: samples/explanation mean={sum(sizes)/len(sizes):.1f} max={max(sizes)}")


if __name__ == "__main__":
    main()
