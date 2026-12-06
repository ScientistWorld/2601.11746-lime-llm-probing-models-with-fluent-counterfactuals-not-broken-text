"""Rank-based, tie-aware token-attribution metrics (evaluator-owned).

Every metric is computed per instance and macro-averaged, and depends only on
the ordering of the attribution scores within an instance. Ties are resolved
in expectation (random tie-breaking), never by token position, so constant or
degenerate outputs get chance-level credit rather than a positional bonus.
"""

from __future__ import annotations

import math

import numpy as np


def _tie_groups_desc(scores: np.ndarray) -> list[np.ndarray]:
    """Index groups of equal score, from highest to lowest."""
    order = np.argsort(-scores, kind="mergesort")
    groups: list[list[int]] = []
    prev = None
    for idx in order:
        value = scores[idx]
        if prev is None or value != prev:
            groups.append([int(idx)])
            prev = value
        else:
            groups[-1].append(int(idx))
    return [np.asarray(g) for g in groups]


def roc_auc(labels, scores) -> float:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both rationale and non-rationale tokens")
    pos = s[y == 1]
    neg = s[y == 0]
    greater = (pos[:, None] > neg[None, :]).sum()
    equal = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * equal) / (n_pos * n_neg))


def average_precision(labels, scores) -> float:
    """Area under the precision-recall curve as step-wise average precision.

    Tied scores form one threshold (as in scikit-learn), so the value does
    not depend on the order of tied tokens.
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    total_pos = int(y.sum())
    if total_pos == 0:
        raise ValueError("PR-AUC needs at least one rationale token")
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for group in _tie_groups_desc(s):
        g_pos = int(y[group].sum())
        tp += g_pos
        fp += len(group) - g_pos
        recall = tp / total_pos
        precision = tp / (tp + fp)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return float(area)


def topk_rationale_recall(labels, scores) -> float:
    """Expected share of rationale tokens among the top-k, k = #rationale tokens."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    k = int(y.sum())
    if k == 0:
        raise ValueError("top-k recall needs at least one rationale token")
    remaining = k
    hits = 0.0
    for group in _tie_groups_desc(s):
        if remaining <= 0:
            break
        g_pos = int(y[group].sum())
        take = min(remaining, len(group))
        hits += take * g_pos / len(group)
        remaining -= take
    return float(hits / k)


def rationale_ndcg(labels, scores) -> float:
    """Expected nDCG under random tie-breaking."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    k = int(y.sum())
    if k == 0:
        raise ValueError("nDCG needs at least one rationale token")
    rank = 1
    dcg = 0.0
    for group in _tie_groups_desc(s):
        size = len(group)
        discounts = [1.0 / math.log2(r + 1) for r in range(rank, rank + size)]
        dcg += int(y[group].sum()) * (sum(discounts) / size)
        rank += size
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, k + 1))
    return float(dcg / ideal)


def trigger_auc(n_tokens: int, trigger_index: int, scores) -> float:
    """Share of the other tokens scored below the planted trigger (ties count half)."""
    s = np.asarray(scores, dtype=float)
    if len(s) != n_tokens or n_tokens < 2:
        raise ValueError("bad trigger scoring input")
    t = s[trigger_index]
    others = np.delete(s, trigger_index)
    return float(((others < t).sum() + 0.5 * (others == t).sum()) / len(others))


RATIONALE_METRICS = {
    "roc_auc": roc_auc,
    "pr_auc": average_precision,
    "topk_rationale_recall": topk_rationale_recall,
    "rationale_ndcg": rationale_ndcg,
}
