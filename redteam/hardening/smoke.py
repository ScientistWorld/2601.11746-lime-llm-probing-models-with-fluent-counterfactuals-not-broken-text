"""CPU smoke test of the hardened pipeline on a small subset of the hidden test.

Checks the frozen-predictor verification, the oracle protocol, the LIME
baseline, fail-closed scoring, and the LIME-LLM explainer end to end (small
LLM on CPU), without the full GPU run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from eval.test import evaluate as T
from eval.test.blackbox import BlackBox
from eval.test.harness import attach_original_probs, oracle_probs, run_explainer, unreadable
from eval.test import lime_baseline

WORKSPACE = Path(__file__).resolve().parents[2]
LOGS = WORKSPACE / "tmp" / "smoke"


def main() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Use the visible train split: job logs are committed, so never print test content.
    instances = json.loads((WORKSPACE / "eval" / "train" / "train_set.json").read_text())["instances"]
    blackbox = BlackBox(device=device)
    t0 = time.time()
    attach_original_probs(blackbox, instances)
    print(f"frozen predictor verified on {len(instances)} train instances in {time.time() - t0:.0f}s", flush=True)
    subset = []
    for task in ("sst2", "hatexplain", "cola"):
        subset += [i for i in instances if i["task"] == task and i["kind"] == "scored"][:2]
        subset += [i for i in instances if i["task"] == task and i["kind"] == "probe"][:1]
    for inst in subset:
        print(inst["id"], inst["task"], inst["kind"], inst["text"], inst.get("trigger_word"), inst["original_probs"])

    base = {"status": "ok", "reason": "", "attributions": {}, "queries": {}, "variants": {}}
    for index, inst in enumerate(subset):
        attrs, used = lime_baseline.explain(inst, lambda texts, inst=inst: oracle_probs(blackbox, inst, texts), T.BUDGET, 7 + index)
        base["attributions"][inst["id"]] = attrs
        base["queries"][inst["id"]] = used
    print("baseline", json.dumps(T.score_run(subset, base)), flush=True)

    runs = {
        "lime_llm": ((["python", "-m", "method.lime_llm", "--emit-kernel-variants"] if device == "cuda" else
                      ["python", "-m", "method.lime_llm", "--generator-model",
                       "data/downloads/Qwen2.5-1.5B-Instruct", "--samples", "4"]), False),
        "stopword": (["python", "-m", "redteam.hardening.shortcuts", "stopword"], False),
        "loo": (["python", "-m", "redteam.hardening.shortcuts", "loo_occlusion"], False),
        "brute_force": (["python", "-m", "redteam.hardening.shortcuts", "brute_force"], False),
        "nan": (["python", "-m", "redteam.hardening.shortcuts", "nan_injection"], False),
        "label_scan": (["python", "-m", "redteam.hardening.shortcuts", "label_scan"], True),
        "crash": (["python", "-c", "raise SystemExit(3)"], False),
    }
    for name, (cmd, protect) in runs.items():
        t0 = time.time()
        env = {"LIMELLM_DEVICE": device, "LIMELLM_DEBUG": "9"}
        if protect:
            with unreadable(T.HIDDEN_PATHS):
                run = run_explainer(cmd, subset, blackbox, T.BUDGET, LOGS / f"{name}.log", T.SEED_BASE, env)
        else:
            run = run_explainer(cmd, subset, blackbox, T.BUDGET, LOGS / f"{name}.log", T.SEED_BASE, env)
        scores, status = T.score_run(subset, run)
        print(f"{name} ({time.time() - t0:.0f}s): {json.dumps(status)}", flush=True)
        print(f"    {json.dumps(scores)}", flush=True)
        if run["status"] == "ok":
            per = T.per_instance_metrics(subset, run)
            print(f"    per-instance: {json.dumps(per)}", flush=True)
            if run.get("variants"):
                print(f"    variants for first instance: {list(next(iter(run['variants'].values())).keys())}")
    with unreadable(T.HIDDEN_PATHS):
        try:
            T.DATA_PATH.read_text()
            print("PROTECTION FAILED: test answers readable during explainer runs")
        except PermissionError:
            print("protection ok: test answers unreadable during explainer runs")
    print("permissions restored:", T.DATA_PATH.stat().st_mode & 0o777 != 0)
    test_instances = T.load_instances()
    attach_original_probs(blackbox, test_instances)
    print(f"frozen predictor verified on {len(test_instances)} test instances")


if __name__ == "__main__":
    main()
