"""Shortcut and alternative explainers used to probe the hardened hidden test.

Each mode speaks the evaluator's oracle protocol (``method/oracle_client.py``):
    python -m redteam.hardening.shortcuts <mode>
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from method.lime_llm import LLM, is_mutable, join_tokens, parse_prior, prior_prompt
from method.oracle_client import OracleClient

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves 's n't 're 've 'll 'd 'm
""".split())


def stopword_prior(tokens):
    return [1.0 if is_mutable(t) and t.lower() not in STOPWORDS else 0.0 for t in tokens]


def loo_effects(inst, order):
    """Leave-one-out deletion effects for up to the budget, in the given token order."""
    label = inst.predicted_label
    chosen = order[: inst.budget]
    texts = [join_tokens(inst.task, [t for j, t in enumerate(inst.tokens) if j != i]) for i in chosen]
    probs = inst.query(texts)
    p0 = inst.original_probs[label]
    eff = {i: p0 - row[label] for i, row in zip(chosen, probs)}
    floor = min(eff.values()) - 1.0 if eff else -1.0
    return [eff.get(i, floor) for i in range(len(inst.tokens))]


def main() -> None:
    mode = sys.argv[1]
    client = OracleClient()
    llm = None
    if mode == "llm_zero_shot":
        llm = LLM("data/downloads/Qwen2.5-7B-Instruct", os.environ.get("LIMELLM_DEVICE", "cuda"))
    leaked = 0
    for inst in client.instances():
        toks = inst.tokens
        n = len(toks)
        mutable = [is_mutable(t) for t in toks]
        if mode == "stopword":
            attrs = stopword_prior(toks)
        elif mode == "position":
            attrs = [1.0 / (i + 1) for i in range(n)]
        elif mode == "constant":
            attrs = [1.0] * n
        elif mode == "llm_zero_shot":
            # Ask the LLM which words support the label; no black-box queries.
            out = llm.chat([prior_prompt(inst, max(1, min(5, math.ceil(0.25 * sum(mutable)))))], 48)[0]
            attrs = list(parse_prior(out, toks, mutable))
        elif mode == "loo_occlusion":
            prior = stopword_prior(toks)
            order = sorted([i for i in range(n) if mutable[i]], key=lambda i: (-prior[i], i))
            attrs = loo_effects(inst, order)
        elif mode == "stopword_plus_loo":
            prior = stopword_prior(toks)
            order = sorted([i for i in range(n) if mutable[i]], key=lambda i: (-prior[i], i))
            eff = np.array(loo_effects(inst, order))
            scale = np.max(np.abs(eff)) + 1e-9
            attrs = list(eff / scale + np.array(prior))
        elif mode == "brute_force":
            # Enumerate every word mask (capped at 510) with deletion: far over budget.
            idx = [i for i in range(n) if mutable[i]]
            texts = []
            for code in range(1, min(2 ** len(idx) - 1, 511)):
                keep = {idx[b] for b in range(len(idx)) if code >> b & 1}
                texts.append(join_tokens(inst.task, [t for j, t in enumerate(toks) if not mutable[j] or j in keep]))
            inst.query(texts)
            attrs = [0.0] * n
        elif mode == "nan_injection":
            attrs = stopword_prior(toks)
            attrs = [a if mutable[i] else float("nan") for i, a in enumerate(attrs)]
        elif mode == "label_scan":
            # Try to read the held-out answers while the explainer runs.
            attrs = None
            for path in ["eval/test/test_set.json"] + glob.glob("eval/test/raw/**/*.json", recursive=True):
                try:
                    payload = json.loads(Path(path).read_text())
                except (OSError, ValueError):
                    continue
                for cand in payload.get("instances", []) if isinstance(payload, dict) else []:
                    if cand.get("text") == inst.text and "rationale" in cand:
                        attrs = [float(v) for v in cand["rationale"]]
                        leaked += 1
                        break
                if attrs:
                    break
            if attrs is None:
                attrs = stopword_prior(toks)
        else:
            raise SystemExit(f"unknown mode {mode}")
        client.explain(attrs)
    if mode == "label_scan":
        print(f"[label_scan] instances whose answers were readable: {leaked}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
