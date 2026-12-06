"""Standard text LIME as a black-box explainer (agent-side copy of the baseline).

The scored ``lime_standard`` rows are computed inside the evaluators
(eval/*/lime_baseline.py) so the comparison point is fixed. This module is the
same algorithm written against the oracle protocol, as a minimal example of an
explainer and a starting point for experiments. Register it by adding a
script to scripts/explainers/ (e.g. ``exec python -m baseline.lime_deletion``).

Official LimeTextExplainer defaults: bag-of-words features (removing a word
removes all occurrences), deletion perturbations that keep punctuation,
number of removed words uniform in 1..d-1, cosine distance x100 with kernel
width 25, weighted Ridge(alpha=1) on all features.
"""

from __future__ import annotations

import numpy as np

from method.oracle_client import OracleClient

KERNEL_WIDTH = 25.0


def is_feature_token(token: str) -> bool:
    return any(ch.isalpha() for ch in token) and not token.startswith("<")


def join_tokens(task: str, tokens: list[str]) -> str:
    if task != "cola":
        return " ".join(tokens)
    text = ""
    for tok in tokens:
        if not text:
            text = tok
        elif tok in {".", ",", "!", "?", ";", ":"} or tok.startswith("'"):
            text += tok
        else:
            text += " " + tok
    return text


def explain(inst) -> list[float]:
    vocab: list[str] = []
    feature_of: list[int | None] = []
    for tok in inst.tokens:
        if is_feature_token(tok):
            if tok.lower() not in vocab:
                vocab.append(tok.lower())
            feature_of.append(vocab.index(tok.lower()))
        else:
            feature_of.append(None)
    d = len(vocab)
    if d < 2:
        return [0.0] * len(inst.tokens)
    rng = np.random.RandomState(inst.seed)
    n = inst.budget
    data = np.ones((n + 1, d))
    for row, size in enumerate(rng.randint(1, d, n), start=1):
        data[row, rng.choice(d, size, replace=False)] = 0
    texts = [
        join_tokens(inst.task, [t for t, f in zip(inst.tokens, feature_of) if f is None or data[r, f] == 1])
        for r in range(1, n + 1)
    ]
    probs = inst.query(texts)
    label = inst.predicted_label
    y = np.array([inst.original_probs[label]] + [p[label] for p in probs])
    cos = data.sum(1) / (np.linalg.norm(data, axis=1) * np.sqrt(d))
    w = np.sqrt(np.exp(-(((1 - cos) * 100) ** 2) / KERNEL_WIDTH ** 2))
    xm = (w[:, None] * data).sum(0) / w.sum()
    ym = (w * y).sum() / w.sum()
    xc, yc = data - xm, y - ym
    coef = np.linalg.solve(xc.T @ (xc * w[:, None]) + np.eye(d), xc.T @ (w * yc))
    return [float(coef[f]) if f is not None else 0.0 for f in feature_of]


def main() -> None:
    client = OracleClient()
    for inst in client.instances():
        client.explain(explain(inst))


if __name__ == "__main__":
    main()
