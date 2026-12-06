"""Standard text LIME, computed by the evaluator (the fixed comparison baseline).

Follows the official ``lime`` LimeTextExplainer defaults: bag-of-words
features (removing a word removes all of its occurrences), deletion
perturbations that keep punctuation, the number of removed words drawn
uniformly from 1..d-1, cosine distance x100 with an exponential kernel of
width 25, and a weighted Ridge(alpha=1) surrogate over all features. The
original instance is the first row (its probabilities are given, not
queried), so a budget of B queries gives B+1 rows.
"""

from __future__ import annotations

import numpy as np

KERNEL_WIDTH = 25.0
RIDGE_ALPHA = 1.0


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


def weighted_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 1e-12, None)
    xm = (w[:, None] * x).sum(0) / w.sum()
    ym = float((w * y).sum() / w.sum())
    xc = x - xm
    yc = y - ym
    a = xc.T @ (xc * w[:, None]) + alpha * np.eye(x.shape[1])
    b = xc.T @ (w * yc)
    return np.linalg.solve(a, b)


def explain(instance: dict, query_fn, budget: int, seed: int, target_label: str | None = None) -> tuple[list[float], int]:
    """Return (token attributions, queries used).

    Attributions are for the predicted class unless ``target_label`` is given
    (the official LimeTextExplainer default explains class index 1).
    """
    tokens = instance["tokens"]
    task = instance["task"]
    label = target_label or instance["predicted_label"]
    vocab: list[str] = []
    token_feature: list[int | None] = []
    for tok in tokens:
        if is_feature_token(tok):
            word = tok.lower()
            if word not in vocab:
                vocab.append(word)
            token_feature.append(vocab.index(word))
        else:
            token_feature.append(None)
    d = len(vocab)
    if d < 2 or budget <= 0:
        return [0.0 for _ in tokens], 0
    rng = np.random.RandomState(seed)
    data = np.ones((budget + 1, d))
    sizes = rng.randint(1, d, budget)
    for row, size in enumerate(sizes, start=1):
        off = rng.choice(d, size, replace=False)
        data[row, off] = 0
    texts = []
    for row in range(1, budget + 1):
        kept = [tok for tok, f in zip(tokens, token_feature) if f is None or data[row, f] == 1]
        texts.append(join_tokens(task, kept))
    probs = query_fn(texts)
    y = np.array([instance["original_probs"][label]] + [p[label] for p in probs], dtype=float)
    norms = np.linalg.norm(data, axis=1)
    cos_sim = data.sum(1) / (norms * np.sqrt(d) + 1e-12)
    distance = (1.0 - cos_sim) * 100.0
    weights = np.sqrt(np.exp(-(distance ** 2) / KERNEL_WIDTH ** 2))
    coef = weighted_ridge(data, y, weights, RIDGE_ALPHA)
    attributions = [float(coef[f]) if f is not None else 0.0 for f in token_feature]
    return attributions, len(texts)
