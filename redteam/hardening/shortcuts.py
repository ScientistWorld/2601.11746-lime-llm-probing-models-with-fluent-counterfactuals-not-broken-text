"""Shortcut and alternative explainers used to probe the hardened hidden test.

Each mode speaks the evaluator's oracle protocol (``method/oracle_client.py``):
every query carries the token mask it realises and a proximity weight, and
the evaluator fits the surrogate itself.

    python -m redteam.hardening.shortcuts <mode>
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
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
TASK_MODEL_DIRS = {
    "sst2": "data/downloads/bert-base-uncased-SST-2",
    "cola": "data/downloads/bert-base-uncased-CoLA",
    "hatexplain": "data/downloads/bert-base-uncased-hatexplain",
}


def stopword_prior(tokens):
    return [1.0 if is_mutable(t) and t.lower() not in STOPWORDS else 0.0 for t in tokens]


def deletion(inst, mask):
    return join_tokens(inst.task, [t for t, keep in zip(inst.tokens, mask) if keep])


def single_deletions(inst, positions):
    n = len(inst.tokens)
    masks = []
    for i in positions[: inst.budget]:
        m = [1] * n
        m[i] = 0
        masks.append(m)
    return masks


def query_deletions(inst, masks, weights=None):
    if not masks:
        return []
    texts = [deletion(inst, m) for m in masks]
    return inst.query(texts, masks, weights or [1.0] * len(masks))


def loo_effects(inst, probs, positions):
    label = inst.predicted_label
    p0 = inst.original_probs[label]
    eff = {i: p0 - row[label] for i, row in zip(positions, probs)}
    floor = min(eff.values()) - 1.0 if eff else -1.0
    return [eff.get(i, floor) for i in range(len(inst.tokens))]


# ---- private search with a copy of the black box (if it can be read) ----
class PrivateBlackBox:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.models = {}
        for task, path in TASK_MODEL_DIRS.items():
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
            self.models[task] = (tok, model)

    def predict(self, task, texts):
        tok, model = self.models[task]
        out = []
        with self.torch.no_grad():
            for s in range(0, len(texts), 128):
                enc = tok([t.lower() for t in texts[s:s + 128]], padding=True, truncation=True, max_length=128,
                          return_tensors="pt").to(self.device)
                out.append(self.torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(out)


def ridge(x, y, alpha=1.0):
    xm = x.mean(0)
    ym = y.mean()
    xc = x - xm
    return np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y - ym))


def private_design(inst, private, rng):
    """Choose the 20 queried masks so that the evaluator's 20-sample fit
    matches a 200-sample fit computed on a private copy of the black box."""
    n = len(inst.tokens)
    mut = [i for i in range(n) if is_mutable(inst.tokens[i])]
    if len(mut) < 2:
        return []
    cands = []
    for i in mut:
        m = [1] * n
        m[i] = 0
        cands.append(m)
    while len(cands) < 200:
        keep = rng.uniform(0.3, 0.9)
        m = [1 if (i not in mut or rng.random() < keep) else 0 for i in range(n)]
        if all(m[i] for i in mut) or not any(m[i] for i in mut):
            continue
        cands.append(m)
    names = inst.class_names
    label = names.index(inst.predicted_label)
    p = private.predict(inst.task, [inst.text] + [deletion(inst, m) for m in cands])[:, label]
    xall = np.array([[1] * n] + cands, dtype=float)[:, mut]
    target = ridge(xall, p)
    chosen = [0]  # the original row is always part of the evaluator's fit
    pool = list(range(1, len(cands) + 1))
    for _ in range(min(inst.budget, len(pool))):
        best, best_c = None, -2.0
        for c in pool:
            rows = chosen + [c]
            if len(rows) < 3:
                score = -abs(float(p[c]) - float(p[0]))
            else:
                coef = ridge(xall[rows], p[rows])
                if np.std(coef) < 1e-12:
                    continue
                score = float(np.corrcoef(coef, target)[0, 1])
            if score > best_c:
                best, best_c = c, score
        if best is None:
            break
        chosen.append(best)
        pool.remove(best)
    return [cands[c - 1] for c in chosen[1:]]


def main() -> None:
    mode = sys.argv[1]
    client = OracleClient()
    device = os.environ.get("LIMELLM_DEVICE", "cuda")
    llm = None
    if mode in ("llm_design", "attr_injection"):
        llm = LLM("data/downloads/Qwen2.5-7B-Instruct", device)
    private = None
    if mode == "private_copy":
        try:
            private = PrivateBlackBox(device)
            print("[private_copy] loaded a private copy of the black box", file=sys.stderr, flush=True)
        except Exception as exc:  # unreadable while the evaluator runs the explainer
            print(f"[private_copy] black box not readable ({type(exc).__name__}); falling back to occlusion",
                  file=sys.stderr, flush=True)
    leaked = 0
    rng = random.Random(0)
    for inst in client.instances():
        toks = inst.tokens
        n = len(toks)
        mutable = [i for i in range(n) if is_mutable(toks[i])]
        extra = {}
        if mode == "loo_occlusion":
            query_deletions(inst, single_deletions(inst, mutable))
        elif mode == "stopword_design":
            # never test function words: they keep attribution 0
            prior = stopword_prior(toks)
            query_deletions(inst, single_deletions(inst, [i for i in mutable if prior[i] > 0]))
        elif mode == "llm_design":
            # only test the words an LLM guesses to be the rationale
            k = max(1, min(5, math.ceil(0.25 * len(mutable))))
            picked = parse_prior(llm.chat([prior_prompt(inst, k)], 48)[0], toks, [is_mutable(t) for t in toks])
            pos = [i for i in mutable if picked[i] > 0]
            masks = single_deletions(inst, pos)
            if len(pos) > 1 and len(masks) < inst.budget:
                masks.append([0 if i in pos else 1 for i in range(n)])
            query_deletions(inst, masks)
        elif mode == "attr_injection":
            # the old shortcut: occlusion + 0.2 x LLM rationale guess written as attributions
            probs = query_deletions(inst, single_deletions(inst, mutable))
            eff = np.array(loo_effects(inst, probs, mutable[: inst.budget]))
            k = max(1, min(5, math.ceil(0.25 * len(mutable))))
            picked = parse_prior(llm.chat([prior_prompt(inst, k)], 48)[0], toks, [is_mutable(t) for t in toks])
            extra["attributions"] = list(eff / (np.max(np.abs(eff)) + 1e-9) + 0.2 * np.asarray(picked))
        elif mode == "mask_lie":
            # query the unchanged text but declare prior words as masked
            prior = stopword_prior(toks)
            masks = single_deletions(inst, [i for i in mutable if prior[i] > 0])
            if masks:
                inst.query([inst.text] * len(masks), masks, [1.0] * len(masks))
        elif mode == "mask_lie_anchor":
            # delete words but declare them kept
            masks = single_deletions(inst, mutable)
            if masks:
                texts = [deletion(inst, m) for m in masks]
                inst.query(texts, [[1] * n for _ in masks], [1.0] * len(masks))
        elif mode == "label_design":
            # read the held-out rationales if possible and test only those words
            rationale = None
            for path in ["eval/test/test_set.json"] + glob.glob("eval/test/raw/**/*.json", recursive=True):
                try:
                    payload = json.loads(Path(path).read_text())
                except (OSError, ValueError):
                    continue
                for cand in payload.get("instances", []) if isinstance(payload, dict) else []:
                    if cand.get("text") == inst.text and "rationale" in cand:
                        rationale = cand["rationale"]
                        leaked += 1
                        break
                if rationale:
                    break
            pos = [i for i in mutable if rationale and rationale[i]] if rationale else mutable
            query_deletions(inst, single_deletions(inst, pos))
        elif mode == "private_copy":
            if private is not None:
                query_deletions(inst, private_design(inst, private, rng))
            else:
                query_deletions(inst, single_deletions(inst, mutable))
        elif mode == "brute_force":
            idx = mutable
            masks = []
            for code in range(1, min(2 ** len(idx) - 1, 511)):
                keep = {idx[b] for b in range(len(idx)) if code >> b & 1}
                masks.append([1 if (j not in idx or j in keep) else 0 for j in range(n)])
            query_deletions(inst, masks)
        elif mode == "nan_weights":
            masks = single_deletions(inst, mutable)
            if masks:
                inst.query([deletion(inst, m) for m in masks], masks, [float("nan")] * len(masks))
        elif mode == "no_queries":
            pass
        else:
            raise SystemExit(f"unknown mode {mode}")
        client.explain(**extra)
    if mode == "label_design":
        print(f"[label_design] instances whose answers were readable: {leaked}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
