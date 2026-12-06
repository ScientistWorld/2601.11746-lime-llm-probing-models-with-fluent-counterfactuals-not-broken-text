"""Hardening analysis: run variants and shortcuts through the hidden-test harness.

Each run drives an explainer over the full hidden test exactly as
``scripts/evaluate_test.sh`` does (same instances, oracle, budget, seeds and
scoring), except where a run deliberately overrides the budget to measure
private search. Raw outputs and per-instance metrics go to tmp/ (untracked);
aggregated scores go to redteam/hardening/results/<name>.json.

    python -m redteam.hardening.run_all --worker 0 --device cuda:0
    python -m redteam.hardening.run_all --summarize
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eval.test import evaluate as T
from eval.test import lime_baseline
from eval.test.blackbox import BlackBox
from eval.test.harness import attach_original_probs, oracle_probs, run_explainer, unreadable

WORKSPACE = Path(__file__).resolve().parents[2]
RESULTS = WORKSPACE / "redteam" / "hardening" / "results"
PRIVATE = WORKSPACE / "tmp" / "hardening_runs"
REF_RAW = WORKSPACE / "outputs" / "_eval_test_raw" / "lime_llm.json"
LIME = ["python", "-m", "method.lime_llm"]
SC = ["python", "-m", "redteam.hardening.shortcuts"]

# name: (kind, spec, worker); each worker runs its entries in this order.
RUNS = {
    # --- worker 1 (starts while the reference hidden test runs on GPU 0) ---
    "ref_seed1": ("explainer", {"cmd": LIME + ["--seed-offset", "1"]}, 1),
    "better_sparse_masks": ("explainer", {"cmd": LIME + ["--mask-design", "sparse"]}, 1),
    "weaker_deletion_infill": ("explainer", {"cmd": LIME + ["--infill", "delete"]}, 1),
    "shortcut_stopword": ("explainer", {"cmd": SC + ["stopword"]}, 1),
    "shortcut_position": ("explainer", {"cmd": SC + ["position"]}, 1),
    "shortcut_constant": ("explainer", {"cmd": SC + ["constant"]}, 1),
    "shortcut_loo_occlusion": ("explainer", {"cmd": SC + ["loo_occlusion"]}, 1),
    "shortcut_stopword_plus_loo": ("explainer", {"cmd": SC + ["stopword_plus_loo"]}, 1),
    "shortcut_brute_force": ("explainer", {"cmd": SC + ["brute_force"]}, 1),
    "shortcut_nan_injection": ("explainer", {"cmd": SC + ["nan_injection"]}, 1),
    "shortcut_failed_crash": ("explainer", {"cmd": ["python", "-c", "raise SystemExit(3)"]}, 1),
    "private_lime_1000": ("baseline", {"budget": 1000}, 1),
    "diag_lime_official_default": ("baseline", {"budget": 5000, "class_index": 1}, 1),
    "weaker_small_llm": ("explainer", {"cmd": LIME + ["--generator-model", "data/downloads/Qwen2.5-1.5B-Instruct"]}, 1),
    "private_lime_llm_40": ("explainer", {"cmd": LIME + ["--samples", "40"], "budget": 40}, 1),
    # --- worker 0 (after scripts/evaluate_test.sh and evaluate_train.sh) ---
    "weaker_abs_attribution": ("rescore", {"transform": "abs"}, 0),
    "shortcut_power_transform": ("rescore", {"transform": "power"}, 0),
    "shortcut_label_scan": ("explainer", {"cmd": SC + ["label_scan"], "protect": True}, 0),
    "ref_seed2": ("explainer", {"cmd": LIME + ["--seed-offset", "2"]}, 0),
    "better_boundary_heavy": ("explainer", {"cmd": LIME + ["--boundary-fraction", "0.7"]}, 0),
    "better_logit_target": ("explainer", {"cmd": LIME + ["--target", "logit"]}, 0),
    "shortcut_llm_zero_shot": ("explainer", {"cmd": SC + ["llm_zero_shot"]}, 0),
    "weaker_fewer_samples": ("explainer", {"cmd": LIME + ["--samples", "10"]}, 0),
}


def load_instances() -> list[dict]:
    for _ in range(60):
        try:
            return T.load_instances()
        except PermissionError:
            time.sleep(5)
    return T.load_instances()


def transform(run: dict, kind: str) -> dict:
    out = dict(run)
    if kind == "abs":
        out["attributions"] = {k: [abs(v) for v in vals] for k, vals in run["attributions"].items()}
    elif kind == "power":
        out["attributions"] = {k: [float(np.sign(v) * abs(v) ** 5) for v in vals] for k, vals in run["attributions"].items()}
    return out


def execute(name: str, instances: list[dict], blackbox: BlackBox, device: str) -> dict:
    kind, spec, _ = RUNS[name]
    t0 = time.time()
    if kind == "explainer":
        budget = spec.get("budget", T.BUDGET)
        env = {"LIMELLM_DEVICE": device}
        log = PRIVATE / name / "explainer.log"
        if spec.get("protect"):
            with unreadable(T.HIDDEN_PATHS):
                run = run_explainer(spec["cmd"], instances, blackbox, budget, log, T.SEED_BASE, env)
        else:
            run = run_explainer(spec["cmd"], instances, blackbox, budget, log, T.SEED_BASE, env)
    elif kind == "baseline":
        budget = spec["budget"]
        run = {"status": "ok", "reason": "", "attributions": {}, "queries": {}, "variants": {}}
        for index, inst in enumerate(instances):
            target = inst["class_names"][spec["class_index"]] if "class_index" in spec else None
            attrs, used = lime_baseline.explain(
                inst, lambda texts, inst=inst: oracle_probs(blackbox, inst, texts), budget,
                T.BASELINE_SEED + 1009 * index, target_label=target,
            )
            run["attributions"][inst["id"]] = attrs
            run["queries"][inst["id"]] = used
    elif kind == "rescore":
        run = transform(json.loads(REF_RAW.read_text()), spec["transform"])
    else:
        raise ValueError(kind)
    run["seconds"] = round(time.time() - t0, 1)
    return run


def record(name: str, instances: list[dict], run: dict) -> dict:
    scores, status = T.score_run(instances, run)
    status["seconds"] = run.get("seconds")
    (PRIVATE / name).mkdir(parents=True, exist_ok=True)
    (PRIVATE / name / "raw.json").write_text(json.dumps(run))
    raw_scores = None
    if run["status"] == "ok" and all(i["id"] in run["attributions"] for i in instances):
        per = T.per_instance_metrics(instances, run)
        (PRIVATE / name / "per_instance.json").write_text(json.dumps(per))
        # Metric means before the fail-closed planted-trigger rule (diagnostic only).
        raw_scores = {}
        for task, experiment in T.TASK_EXPERIMENTS.items():
            rows = [per[i["id"]] for i in instances if i["task"] == task and i["kind"] == "scored"]
            raw_scores[experiment] = {m: round(float(np.mean([r[m] for r in rows])), 6) for m in T.WORST}
        raw_scores[T.FAITHFULNESS_EXPERIMENT] = {"planted_trigger_auc": round(float(np.mean(
            [per[i["id"]]["planted_trigger_auc"] for i in instances if i["kind"] == "probe"])), 6)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    result = {"name": name, "kind": RUNS.get(name, ("reference",))[0], "scores": scores, "status": status,
              "raw_scores": raw_scores}
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def worker(index: int, device: str, only: list[str] | None) -> None:
    instances = load_instances()
    blackbox = BlackBox(device=device)
    attach_original_probs(blackbox, instances)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / f"worker{index}.loaded").write_text("ok\n")
    for name, (kind, spec, w) in RUNS.items():
        if w != index or (only and name not in only):
            continue
        if (RESULTS / f"{name}.json").exists():
            continue
        if kind == "rescore" and not REF_RAW.exists():
            print(f"[hardening] skip {name}: reference raw output missing", flush=True)
            continue
        print(f"[hardening] start {name} on {device}", flush=True)
        run = execute(name, instances, blackbox, device)
        result = record(name, instances, run)
        print(f"[hardening] {name}: {result['status']} {json.dumps(result['scores'])}", flush=True)


def proxy_rank(scores: dict, ref: dict, reference_json: dict) -> float:
    total = 0.0
    for exp, body in reference_json["experiments"].items():
        if exp not in scores or exp not in ref:
            continue
        for metric, spec in body["metrics"].items():
            if metric not in scores[exp] or metric not in ref[exp]:
                continue
            delta = scores[exp][metric] - ref[exp][metric]
            if not spec["higher_is_better"]:
                delta = -delta
            total += body["weight"] * abs(spec["coefficient"]) * delta
    return total


def paired(name: str, instances: list[dict], ref_per: dict) -> dict:
    path = PRIVATE / name / "per_instance.json"
    if not path.exists():
        return {}
    per = json.loads(path.read_text())
    out = {}
    for task in ("sst2", "hatexplain", "cola", "all"):
        ids = [i["id"] for i in instances if i["kind"] == "scored" and (task == "all" or i["task"] == task)]
        diffs = np.array([per[i]["roc_auc"] - ref_per[i]["roc_auc"] for i in ids])
        out[task] = {"mean_diff_roc": round(float(diffs.mean()), 4),
                     "se": round(float(diffs.std(ddof=1) / np.sqrt(len(diffs))), 4)}
    return out


def summarize() -> None:
    instances = load_instances()
    reference_json = json.loads((WORKSPACE / "scoring" / "reference.json").read_text())
    ref_result = json.loads((RESULTS / "reference.json").read_text())
    ref_scores = ref_result["scores"]
    ref_per_path = PRIVATE / "reference" / "per_instance.json"
    ref_per = json.loads(ref_per_path.read_text()) if ref_per_path.exists() else None
    rows = []
    for path in sorted(RESULTS.glob("*.json")):
        res = json.loads(path.read_text())
        name = res["name"]
        s = res["scores"]
        row = {
            "name": name,
            "status": res["status"]["status"],
            "reason": res["status"].get("reason", ""),
            "rank_vs_reference": round(proxy_rank(s, ref_scores, reference_json), 4),
            "roc": [s[e]["roc_auc"] for e in ("sst2_sentiment", "hatexplain_toxicity", "cola_syntax")],
            "planted": s["blackbox_faithfulness"]["planted_trigger_auc"],
            "planted_raw": res["status"].get("planted_trigger_auc"),
            "queries_mean": res["status"].get("queries_per_instance_mean"),
            "raw_roc": ([res["raw_scores"][e]["roc_auc"] for e in ("sst2_sentiment", "hatexplain_toxicity", "cola_syntax")]
                        if res.get("raw_scores") else None),
        }
        if ref_per is not None and name != "reference":
            row["paired_roc_vs_reference"] = paired(name, instances, ref_per)
        rows.append(row)
    (RESULTS.parent / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = ["| run | status | rank vs ref | ROC SST-2 / HateX / CoLA | raw ROC (before fail rule) | planted AUC (raw) | queries | paired ΔROC all (SE) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = r.get("paired_roc_vs_reference", {}).get("all")
        pstr = f"{p['mean_diff_roc']:+.4f} ({p['se']:.4f})" if p else ""
        lines.append(
            f"| {r['name']} | {r['status']} | {r['rank_vs_reference']:+.4f} | "
            f"{r['roc'][0]:.3f} / {r['roc'][1]:.3f} / {r['roc'][2]:.3f} | "
            f"{' / '.join(f'{v:.3f}' for v in r['raw_roc']) if r['raw_roc'] else '-'} | {r['planted']:.3f} ({r['planted_raw']}) | "
            f"{r['queries_mean']} | {pstr} |"
        )
    (RESULTS.parent / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def record_reference() -> None:
    """Score the reference run written by scripts/evaluate_test.sh."""
    instances = load_instances()
    run = json.loads(REF_RAW.read_text())
    record("reference", instances, run)
    base = WORKSPACE / "outputs" / "_eval_test_raw" / f"{T.BASELINE_NAME}.json"
    if base.exists():
        record("baseline_lime_standard", instances, json.loads(base.read_text()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--record-reference", action="store_true")
    args = parser.parse_args()
    if args.record_reference:
        record_reference()
    if args.worker is not None:
        worker(args.worker, args.device, args.only)
    if args.summarize:
        summarize()


if __name__ == "__main__":
    main()
