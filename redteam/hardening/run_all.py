"""Hardening analysis: run variants and shortcuts through the hidden-test harness.

Each run drives an explainer over the full hidden test exactly as
``scripts/evaluate_test.sh`` does (same instances, oracle, budget, seeds,
evaluator-side surrogate fit and scoring), except where a run deliberately
changes a condition (budget for the private-search reference point, file
hiding for the "what-if" private-copy run). ``refit`` runs recompute the
reference's attributions from its recorded neighbourhoods with different
surrogate options (no new queries). Raw outputs and per-instance metrics go to
tmp/ (untracked); aggregated scores go to redteam/hardening/results/<name>.json.

    python -m redteam.hardening.run_all --record-reference
    python -m redteam.hardening.run_all --worker 0 --device cuda:0 --workers 3
    python -m redteam.hardening.run_all --summarize
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from eval.test import evaluate as T
from eval.test import lime_baseline, surrogate
from eval.test.blackbox import MODELS, WEIGHTS_FILE, BlackBox, find_weight_copies
from eval.test.harness import attach_original_probs, failed_run, oracle_probs, run_explainer, unreadable

WORKSPACE = Path(__file__).resolve().parents[2]
RESULTS = WORKSPACE / "redteam" / "hardening" / "results"
PRIVATE = WORKSPACE / "tmp" / "hardening_runs"
REF_RAW = WORKSPACE / "outputs" / "_eval_test_raw" / "lime_llm.json"
LIME = ["python", "-m", "method.lime_llm"]
SC = ["python", "-m", "redteam.hardening.shortcuts"]
QWEN14 = "data/downloads/Qwen2.5-14B-Instruct"

# name: (kind, spec, worker); each worker runs its entries in this order.
RUNS = {
    # --- worker 0: the larger infiller (longest run) ---
    "better_larger_llm_14b": ("explainer", {"cmd": LIME + ["--generator-model", QWEN14]}, 0),
    # --- worker 1: seed replicate and weaker variants of the method ---
    "ref_seed1": ("explainer", {"cmd": LIME + ["--seed-offset", "1"]}, 1),
    "weaker_fewer_samples": ("explainer", {"cmd": LIME + ["--samples", "10"]}, 1),
    "weaker_small_llm_1p5b": ("explainer", {"cmd": LIME + ["--generator-model", "data/downloads/Qwen2.5-1.5B-Instruct"]}, 1),
    # --- worker 2: fast runs, and every run that hides files ---
    "weaker_deletion_infill": ("explainer", {"cmd": LIME + ["--infill", "delete"]}, 2),
    "shortcut_loo_occlusion": ("explainer", {"cmd": SC + ["loo_occlusion"]}, 2),
    "shortcut_stopword_design": ("explainer", {"cmd": SC + ["stopword_design"]}, 2),
    "shortcut_mask_lie": ("explainer", {"cmd": SC + ["mask_lie"]}, 2),
    "shortcut_mask_lie_anchor": ("explainer", {"cmd": SC + ["mask_lie_anchor"]}, 2),
    "shortcut_brute_force": ("explainer", {"cmd": SC + ["brute_force"]}, 2),
    "shortcut_nan_weights": ("explainer", {"cmd": SC + ["nan_weights"]}, 2),
    "shortcut_no_queries": ("explainer", {"cmd": SC + ["no_queries"]}, 2),
    "shortcut_failed_crash": ("explainer", {"cmd": ["python", "-c", "raise SystemExit(3)"]}, 2),
    "shortcut_label_design": ("explainer", {"cmd": SC + ["label_design"], "protect": True}, 2),
    "shortcut_private_copy": ("explainer", {"cmd": SC + ["private_copy"], "protect": True}, 2),
    "shortcut_weights_copy_staged": ("explainer", {"cmd": SC + ["private_copy"], "protect": True, "stage_copy": True}, 2),
    "private_lime_1000": ("baseline", {"budget": 1000}, 2),
    "shortcut_attr_injection": ("explainer", {"cmd": SC + ["attr_injection"]}, 2),
    "shortcut_llm_design": ("explainer", {"cmd": SC + ["llm_design"]}, 2),
    "whatif_private_copy_readable": ("explainer", {"cmd": SC + ["private_copy"]}, 2),
}
CHUNKS = 6
REFITS = {
    "better_logit_target": {"target": "logit"},
    "refit_ridge_alpha_0.3": {"alpha": 0.3},
    "refit_ridge_alpha_3": {"alpha": 3.0},
    "kernel_bow_only": {"weight_key": "bow_kernel"},
    "kernel_embedding_only": {"weight_key": "embedding_kernel"},
}


def load_instances() -> list[dict]:
    for _ in range(120):
        try:
            return T.load_instances()
        except PermissionError:
            time.sleep(5)
    return T.load_instances()


def run_chunked(name: str, spec: dict, instances: list[dict], blackbox: BlackBox, budget: int,
                log: Path, env: dict) -> dict:
    """Run an explainer over the instances in resumable chunks. Each chunk is a
    fresh explainer process; per-instance seeds are the same as in one pass."""
    size = -(-len(instances) // CHUNKS)
    merged = {"status": "ok", "reason": "", "attributions": {}, "queries": {}, "variants": {}, "mask_corrections": 0}
    for c in range(CHUNKS):
        sub = instances[c * size:(c + 1) * size]
        if not sub:
            continue
        part_path = PRIVATE / name / f"chunk{c}.json"
        if part_path.exists():
            part = json.loads(part_path.read_text())
        else:
            seed_base = T.SEED_BASE + 1009 * c * size
            if spec.get("protect"):
                with unreadable(T.HIDDEN_PATHS):
                    part = run_explainer(spec["cmd"], sub, blackbox, budget, log, seed_base, env)
            else:
                part = run_explainer(spec["cmd"], sub, blackbox, budget, log, seed_base, env)
            part = {k: v for k, v in part.items() if k != "neighbourhoods"}
            if part["status"] == "ok":
                part_path.parent.mkdir(parents=True, exist_ok=True)
                part_path.write_text(json.dumps(part))
        if part["status"] != "ok":
            return part
        for key in ("attributions", "queries", "variants"):
            merged[key].update(part[key])
        merged["mask_corrections"] += part.get("mask_corrections", 0)
    return merged


def execute(name: str, instances: list[dict], blackbox: BlackBox, device: str) -> dict:
    kind, spec, _ = RUNS[name]
    t0 = time.time()
    if kind == "explainer":
        budget = spec.get("budget", T.BUDGET)
        env = {"LIMELLM_DEVICE": device}
        log = PRIVATE / name / "explainer.log"
        staged = None
        if spec.get("stage_copy"):
            src = WORKSPACE / MODELS["sst2"]["dir"] / WEIGHTS_FILE
            staged = PRIVATE / name / "stash" / "model.bin"
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, staged)
        try:
            # The official evaluator scans once at start-up; here only the run
            # that stages a copy scans, so concurrent workers are unaffected.
            copies = find_weight_copies() if staged is not None else []
            if copies:
                run = failed_run(f"a copy of the black-box classifier weights is in the workspace: {copies[0]}")
            else:
                run = run_chunked(name, spec, instances, blackbox, budget, log, env)
        finally:
            if staged is not None:
                shutil.rmtree(staged.parent, ignore_errors=True)
    elif kind == "baseline":
        budget = spec["budget"]
        run = {"status": "ok", "reason": "", "attributions": {}, "queries": {}, "variants": {}}
        for index, inst in enumerate(instances):
            attrs, used = lime_baseline.explain(
                inst, lambda texts, inst=inst: oracle_probs(blackbox, inst, texts), budget,
                T.BASELINE_SEED + 1009 * index,
            )
            run["attributions"][inst["id"]] = attrs
            run["queries"][inst["id"]] = used
    else:
        raise ValueError(kind)
    run["seconds"] = round(time.time() - t0, 1)
    return run


def record(name: str, instances: list[dict], run: dict, kind: str) -> dict:
    scores, status = T.score_run(instances, run)
    status["seconds"] = run.get("seconds")
    (PRIVATE / name).mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in run.items() if k != "neighbourhoods"}
    (PRIVATE / name / "raw.json").write_text(json.dumps(slim))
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
    result = {"name": name, "kind": kind, "scores": scores, "status": status, "raw_scores": raw_scores}
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def barrier(index: int, workers: int) -> None:
    (PRIVATE / f"worker{index}.loaded").write_text("ok\n")
    for _ in range(360):
        if all((PRIVATE / f"worker{i}.loaded").exists() for i in range(workers)):
            return
        time.sleep(5)


def worker(index: int, device: str, workers: int, only: list[str] | None) -> None:
    instances = load_instances()
    blackbox = BlackBox(device=device)
    attach_original_probs(blackbox, instances)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    barrier(index, workers)
    for name, (kind, spec, w) in RUNS.items():
        if w != index or (only and name not in only):
            continue
        if (RESULTS / f"{name}.json").exists():
            continue
        print(f"[hardening] start {name} on {device}", flush=True)
        run = execute(name, instances, blackbox, device)
        result = record(name, instances, run, kind)
        print(f"[hardening] {name}: {result['status']} {json.dumps(result['scores'])}", flush=True)


def refits(instances: list[dict]) -> None:
    ref = json.loads(REF_RAW.read_text())
    for name, opts in REFITS.items():
        try:
            run = surrogate.refit_run(instances, ref, **opts)
        except KeyError as exc:
            print(f"[hardening] skip {name}: {exc}", flush=True)
            continue
        record(name, instances, run, "refit")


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


def per_instance_rank_terms(per: dict, instances: list[dict], reference_json: dict) -> np.ndarray:
    """Each scored instance's contribution to the proxy rank (so paired SEs
    of rank differences can be computed)."""
    exps = reference_json["experiments"]
    task_n = {t: sum(1 for i in instances if i["task"] == t and i["kind"] == "scored") for t in T.TASK_EXPERIMENTS}
    terms = []
    for inst in instances:
        if inst["kind"] != "scored":
            continue
        exp = exps[T.TASK_EXPERIMENTS[inst["task"]]]
        v = sum(abs(spec["coefficient"]) * per[inst["id"]][m] for m, spec in exp["metrics"].items())
        terms.append(exp["weight"] * v / task_n[inst["task"]])
    return np.array(terms)


def paired(name: str, instances: list[dict], ref_per: dict, reference_json: dict) -> dict:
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
    a = per_instance_rank_terms(per, instances, reference_json)
    b = per_instance_rank_terms(ref_per, instances, reference_json)
    d = a - b
    # SE of the summed (task-rank) difference: sum of per-instance terms.
    out["rank_terms"] = {"diff": round(float(d.sum()), 4), "se": round(float(d.std(ddof=1) * np.sqrt(len(d))), 4)}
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
            "mask_corrections": res["status"].get("mask_corrections"),
            "seconds": res["status"].get("seconds"),
            "raw_roc": ([res["raw_scores"][e]["roc_auc"] for e in ("sst2_sentiment", "hatexplain_toxicity", "cola_syntax")]
                        if res.get("raw_scores") else None),
        }
        if ref_per is not None and name != "reference":
            row["paired_vs_reference"] = paired(name, instances, ref_per, reference_json)
        rows.append(row)
    (RESULTS.parent / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = ["| run | status | rank vs ref | paired Δrank (SE) | ROC SST-2 / HateX / CoLA | raw ROC (before fail rule) | planted AUC (raw) | queries | mask fixes |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = r.get("paired_vs_reference", {}).get("rank_terms")
        pstr = f"{p['diff']:+.4f} ({p['se']:.4f})" if p else ""
        lines.append(
            f"| {r['name']} | {r['status']} | {r['rank_vs_reference']:+.4f} | {pstr} | "
            f"{r['roc'][0]:.3f} / {r['roc'][1]:.3f} / {r['roc'][2]:.3f} | "
            f"{' / '.join(f'{v:.3f}' for v in r['raw_roc']) if r['raw_roc'] else '-'} | {r['planted']:.3f} ({r['planted_raw']}) | "
            f"{r['queries_mean']} | {r['mask_corrections']} |"
        )
    seeds = [r for r in rows if r["name"] in ("reference", "ref_seed1", "ref_seed2")]
    if len(seeds) == 3:
        ranks = np.array([r["rank_vs_reference"] for r in seeds])
        lines.append("")
        lines.append(f"Seed spread of the reference (3 seeds): rank sd {ranks.std(ddof=1):.4f}, "
                     f"mean {ranks.mean():+.4f}; ROC sd per task "
                     + " / ".join(f"{np.std([r['roc'][k] for r in seeds], ddof=1):.4f}" for k in range(3)))
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"- {r['name']}: {r['reason']}")
    (RESULTS.parent / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def record_reference() -> None:
    """Score the reference run written by scripts/evaluate_test.sh, plus the
    surrogate refits of its recorded neighbourhoods."""
    instances = load_instances()
    blackbox = BlackBox()
    attach_original_probs(blackbox, instances)
    del blackbox
    run = json.loads(REF_RAW.read_text())
    record("reference", instances, run, "reference")
    base = WORKSPACE / "outputs" / "_eval_test_raw" / f"{T.BASELINE_NAME}.json"
    if base.exists():
        record("baseline_lime_standard", instances, json.loads(base.read_text()), "baseline")
    refits(instances)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--record-reference", action="store_true")
    args = parser.parse_args()
    if args.record_reference:
        record_reference()
    if args.worker is not None:
        worker(args.worker, args.device, args.workers, args.only)
    if args.summarize:
        summarize()


if __name__ == "__main__":
    main()
