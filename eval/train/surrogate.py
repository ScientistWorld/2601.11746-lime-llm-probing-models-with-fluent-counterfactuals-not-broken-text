"""Evaluator-owned local surrogate (the paper's Eq. 4) and mask verification.

An explainer does not hand in attribution scores. It hands in its local
neighbourhood: for every query text, the binary token mask the text realises
(1 = the original token is kept verbatim, 0 = the token's slot was replaced
or deleted) and a proximity weight in [0, 1]. The evaluator

  1. checks that each text keeps the mask-1 tokens verbatim and in order,
     with replacements only where the mask is 0 (anchor verification);
  2. treats a masked token whose own text survives inside its slot's
     replacement as present (the black box still sees it);
  3. fits the weighted ridge surrogate on (mask, black-box probability of the
     predicted class) with the original instance as an extra row of weight 1;
  4. uses the surrogate coefficients as the token attributions.

So every scored number is recomputed from the oracle's own answers; nothing
the explainer writes can be added to the attributions afterwards.
"""

from __future__ import annotations

import math
import re

import numpy as np

UNIT_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")
TARGETS = ("prob", "logit")
ALPHA_RANGE = (1e-3, 1e3)
LOGIT_CLIP = 1e-4


class MaskError(ValueError):
    pass


def units(text: str) -> list[str]:
    return UNIT_RE.findall(str(text).lower())


def _find(hay: list[str], needle: list[str], start: int) -> int:
    n = len(needle)
    for i in range(start, len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i
    return -1


def effective_mask(tokens: list[str], mask: list[int], text: str) -> list[int]:
    """Verify ``text`` against ``mask``; return the mask the black box saw.

    Raises MaskError if a kept token is missing, out of order, or if text was
    added where the mask keeps adjacent tokens together.
    """
    hay = units(text)
    segments: list[tuple[int, list[int]]] = []
    for i, m in enumerate(mask):
        if segments and segments[-1][0] == m:
            segments[-1][1].append(i)
        else:
            segments.append((m, [i]))
    token_units = [units(t) for t in tokens]
    gaps: dict[int, list[str]] = {}
    pos = 0
    last = len(segments) - 1
    for s, (kept, idx) in enumerate(segments):
        if not kept:
            if s == last:
                gaps[s] = hay[pos:]
                pos = len(hay)
            continue
        needle = [u for j in idx for u in token_units[j]]
        if s == 0:
            start = 0 if hay[:len(needle)] == needle else -1
            if last == 0 and len(hay) != len(needle):
                start = -1
        elif s == last:
            start = len(hay) - len(needle)
            if start < pos or hay[start:] != needle:
                start = -1
        else:
            start = _find(hay, needle, pos)
        if start < 0:
            raise MaskError("a kept (mask = 1) token is missing or out of order in the query text")
        if s > 0:
            gaps[s - 1] = hay[pos:start]
        pos = start + len(needle)
    eff = [1 if m else 0 for m in mask]
    for s, gap in gaps.items():
        for j in segments[s][1]:
            needle = token_units[j]
            if needle and _find(gap, needle, 0) >= 0:
                eff[j] = 1
    return eff


def weighted_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 1e-6, None)
    xm = (w[:, None] * x).sum(0) / w.sum()
    ym = float((w * y).sum() / w.sum())
    xc = x - xm
    yc = y - ym
    a = xc.T @ (xc * w[:, None]) + alpha * np.eye(x.shape[1])
    b = xc.T @ (w * yc)
    return np.linalg.solve(a, b)


def transform(p: np.ndarray, target: str) -> np.ndarray:
    if target == "logit":
        q = np.clip(p, LOGIT_CLIP, 1 - LOGIT_CLIP)
        return np.log(q / (1 - q))
    return p


def fit(n_tokens: int, original_y: float, samples: list[dict], target: str = "prob",
        alpha: float = 1.0, weight_key: str | None = None) -> list[float]:
    """Token attributions = surrogate coefficients for the predicted class."""
    rows = [np.ones(n_tokens)]
    ys = [float(original_y)]
    ws = [1.0]
    for s in samples:
        rows.append(np.asarray(s["mask"], dtype=float))
        ys.append(float(s["y"]))
        ws.append(float(s["weight"] if weight_key is None else s["variant_weights"][weight_key]))
    if not samples:
        return [0.0] * n_tokens
    x = np.vstack(rows)
    y = transform(np.asarray(ys, dtype=float), target)
    coef = weighted_ridge(x, y, np.asarray(ws), alpha)
    return [float(v) for v in coef]


def check_weight(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("weights must be numbers")
    v = float(value)
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        raise ValueError("weights must lie in [0, 1]")
    return v


def check_fit_options(msg: dict) -> tuple[str, float]:
    target = msg.get("target", "prob")
    alpha = msg.get("ridge_alpha", 1.0)
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError("ridge_alpha must be a finite number")
    alpha = float(alpha)
    if not ALPHA_RANGE[0] <= alpha <= ALPHA_RANGE[1]:
        raise ValueError(f"ridge_alpha must lie in [{ALPHA_RANGE[0]}, {ALPHA_RANGE[1]}]")
    return target, alpha


def refit_run(instances: list[dict], run: dict, target: str | None = None, alpha: float | None = None,
              weight_key: str | None = None) -> dict:
    """Recompute a saved run's attributions from its recorded neighbourhoods
    (used for analyses that change only the surrogate options)."""
    out = dict(run)
    out["attributions"] = {}
    for inst in instances:
        hood = run["neighbourhoods"][inst["id"]]
        samples = hood["samples"]
        if weight_key is not None and not all(weight_key in s.get("variant_weights", {}) for s in samples):
            raise KeyError(f"variant weights {weight_key!r} missing for {inst['id']}")
        out["attributions"][inst["id"]] = fit(
            len(inst["tokens"]), inst["original_probs"][inst["predicted_label"]], samples,
            target or hood["target"], hood["ridge_alpha"] if alpha is None else alpha, weight_key,
        )
    return out
