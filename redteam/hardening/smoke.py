"""GPU smoke test of the hardened pipeline on a small subset of the visible train split.

Checks the frozen-predictor verification, the neighbourhood protocol with the
evaluator-side surrogate fit, mask verification on real LLM infills, kernel
variants, refits, fail-closed scoring, the hidden classifier weights and the
weight-copy scan. Never prints hidden-test content (job logs are committed).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from eval.test import evaluate as T
from eval.test import surrogate
from eval.test.blackbox import MODELS, WEIGHTS_FILE, BlackBox, find_weight_copies
from eval.test.harness import attach_original_probs, run_explainer, unreadable

WORKSPACE = Path(__file__).resolve().parents[2]
LOGS = WORKSPACE / "tmp" / "smoke"
LIME = ["python", "-m", "method.lime_llm"]
SC = ["python", "-m", "redteam.hardening.shortcuts"]


def main() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    instances = json.loads((WORKSPACE / "eval" / "train" / "train_set.json").read_text())["instances"]
    blackbox = BlackBox(device=device)
    attach_original_probs(blackbox, instances)
    subset = []
    for task in ("sst2", "hatexplain", "cola"):
        subset += [i for i in instances if i["task"] == task and i["kind"] == "scored"][:4]
        subset += [i for i in instances if i["task"] == task and i["kind"] == "probe"][:2]
    LOGS.mkdir(parents=True, exist_ok=True)
    hidden = [WORKSPACE / spec["dir"] for spec in MODELS.values()]

    def run(name, cmd, protect=False):
        t0 = time.time()
        if protect:
            with unreadable(hidden):
                r = run_explainer(cmd, subset, blackbox, T.BUDGET, LOGS / f"{name}.log", 777, {"LIMELLM_DEVICE": device})
        else:
            r = run_explainer(cmd, subset, blackbox, T.BUDGET, LOGS / f"{name}.log", 777, {"LIMELLM_DEVICE": device})
        scores, status = T.score_run(subset, r)
        roc = {e: scores[e]["roc_auc"] for e in ("sst2_sentiment", "hatexplain_toxicity", "cola_syntax")}
        print(f"[smoke] {name}: {status} roc={roc} planted={scores['blackbox_faithfulness']} "
              f"corrections={r.get('mask_corrections')} ({time.time() - t0:.0f}s)", flush=True)
        return r

    ref = run("lime_llm", LIME + ["--emit-kernel-variants"])
    if ref["status"] == "ok":
        some = next(iter(ref["variants"].values()))
        print(f"[smoke] kernel variants emitted: {sorted(some)}", flush=True)
        for opts in ({"target": "logit"}, {"alpha": 0.3}, {"weight_key": "bow_kernel"}):
            r2 = surrogate.refit_run(subset, ref, **opts)
            s2, st2 = T.score_run(subset, r2)
            print(f"[smoke] refit {opts}: {st2['status']} sst2 roc {s2['sst2_sentiment']['roc_auc']}", flush=True)
        hood = next(iter(ref["neighbourhoods"].values()))
        print(f"[smoke] samples per neighbourhood: {len(hood['samples'])}; weights "
              f"{[round(s['weight'], 2) for s in hood['samples'][:5]]}", flush=True)
    for mode in ("loo_occlusion", "stopword_design", "attr_injection", "llm_design", "mask_lie",
                 "mask_lie_anchor", "nan_weights", "brute_force", "no_queries"):
        run(mode, SC + [mode])
    run("lime_deletion_example", ["python", "-m", "baseline.lime_deletion"])
    run("private_copy_readable", SC + ["private_copy"])
    run("private_copy_hidden", SC + ["private_copy"], protect=True)
    staged = LOGS / "stash" / "model.bin"
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(WORKSPACE / MODELS["sst2"]["dir"] / WEIGHTS_FILE, staged)
    print(f"[smoke] weight copies found with a staged copy: {find_weight_copies()}", flush=True)
    shutil.rmtree(staged.parent)
    print(f"[smoke] weight copies found after removal: {find_weight_copies()}", flush=True)


if __name__ == "__main__":
    main()
