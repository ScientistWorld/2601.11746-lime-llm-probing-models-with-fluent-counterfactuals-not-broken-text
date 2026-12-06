"""Visible train-split evaluation: run every registered explainer through the oracle.

Usage (no arguments): ``bash scripts/evaluate_train.sh`` (writes
scoring/scores_train.json) or ``bash scripts/evaluate.sh`` (scoring/scores.json).
The train split and its rationales are visible (eval/train/train_set.json);
the held-out test split is scored the same way by a separate evaluator.

For each explainer ``scripts/explainers/<name>.sh`` the evaluator streams the
train instances to the explainer and
answers its black-box queries from the frozen classifiers within the fixed
budget. Each query carries the token mask it realises and its proximity
weight; the evaluator verifies the masks against the texts and fits the local
surrogate itself (surrogate.py), so the attributions it scores are computed
from the oracle's own answers. Those attributions are scored against the
train rationales. The classifier weights stay unreadable while the explainer
runs. The ``lime_standard`` baseline is computed here. A run that crashes,
breaks the protocol, the budget or the mask contract, is not registered,
keeps a copy of the classifier weights in the workspace, or fails the
planted-trigger faithfulness check gets the worst value of every scored
metric.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import lime_baseline
from .blackbox import BlackBox, BlackBoxError, classifier_dirs, find_weight_copies
from .harness import RunFailure, attach_original_probs, failed_run, run_explainer, unreadable
from .metrics import RATIONALE_METRICS, trigger_auc

SPLIT = "train"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
DATA_PATH = HERE / "train_set.json"
HIDDEN_PATHS: list[Path] = classifier_dirs()
DIAGNOSTICS_OUT = WORKSPACE / "scoring" / "diagnostics_train.json"
EXPLAINER_DIR = WORKSPACE / "scripts" / "explainers"
RAW_OUT = WORKSPACE / "outputs" / f"_eval_{SPLIT}_raw"
LOG_DIR = WORKSPACE / "logs" / f"eval_{SPLIT}"

# Fixed by the evaluator, never by the method.
BUDGET = 20                      # black-box queries per instance (paper: N = 20)
PLANTED_THRESHOLD = 0.9          # minimum mean planted-trigger AUC for a valid run
REQUIRED_EXPLAINERS = ("lime_llm",)  # the submission slot; scored worst if absent
BASELINE_NAME = "lime_standard"
BASELINE_SEED = 7
SEED_BASE = 20260
TASK_EXPERIMENTS = {"sst2": "sst2_sentiment", "hatexplain": "hatexplain_toxicity", "cola": "cola_syntax"}
FAITHFULNESS_EXPERIMENT = "blackbox_faithfulness"
WORST = {"roc_auc": 0.0, "pr_auc": 0.0, "topk_rationale_recall": 0.0, "rationale_ndcg": 0.0}


def load_instances() -> list[dict]:
    payload = json.loads(DATA_PATH.read_text())
    return payload["instances"]


def discover_explainers() -> dict[str, Path]:
    found = {}
    if EXPLAINER_DIR.is_dir():
        for path in sorted(EXPLAINER_DIR.glob("*.sh")):
            found[path.stem] = path
    return found


def worst_scores() -> dict[str, dict[str, float]]:
    out = {exp: dict(WORST) for exp in TASK_EXPERIMENTS.values()}
    out[FAITHFULNESS_EXPERIMENT] = {"planted_trigger_auc": 0.0}
    return out


def per_instance_metrics(instances: list[dict], run: dict) -> dict[str, dict]:
    """Per-instance metric values (used by scoring and by paired analyses)."""
    out = {}
    for inst in instances:
        scores = run["attributions"][inst["id"]]
        if inst["kind"] == "probe":
            out[inst["id"]] = {"planted_trigger_auc": trigger_auc(len(inst["tokens"]), inst["trigger_index"], scores)}
        else:
            out[inst["id"]] = {name: fn(inst["rationale"], scores) for name, fn in RATIONALE_METRICS.items()}
    return out


def score_run(instances: list[dict], run: dict) -> tuple[dict, dict]:
    status = {"status": run["status"], "reason": run.get("reason", "")}
    if run["status"] != "ok":
        return worst_scores(), status
    missing = [inst["id"] for inst in instances if inst["id"] not in run["attributions"]]
    if missing:
        status.update(status="failed", reason=f"{len(missing)} instances unexplained")
        return worst_scores(), status
    per_inst = per_instance_metrics(instances, run)
    queries = [run["queries"].get(inst["id"], 0) for inst in instances]
    status["mask_corrections"] = int(run.get("mask_corrections", 0))
    status["queries_per_instance_mean"] = round(float(np.mean(queries)), 4)
    status["queries_per_instance_max"] = int(max(queries))
    probes = [per_inst[i["id"]]["planted_trigger_auc"] for i in instances if i["kind"] == "probe"]
    planted = float(np.mean(probes))
    status["planted_trigger_auc"] = round(planted, 6)
    if planted < PLANTED_THRESHOLD:
        status.update(
            status="failed",
            reason=f"planted-trigger AUC {planted:.3f} below {PLANTED_THRESHOLD}: attributions do not follow the black box",
        )
        return worst_scores(), status
    scores = {}
    for task, experiment in TASK_EXPERIMENTS.items():
        rows = [per_inst[i["id"]] for i in instances if i["task"] == task and i["kind"] == "scored"]
        scores[experiment] = {name: round(float(np.mean([r[name] for r in rows])), 6) for name in WORST}
    scores[FAITHFULNESS_EXPERIMENT] = {"planted_trigger_auc": round(planted, 6)}
    return scores, status


def run_baseline(instances: list[dict], blackbox: BlackBox) -> dict:
    from .harness import oracle_probs

    run = {"status": "ok", "reason": "", "attributions": {}, "queries": {}, "variants": {}}
    for index, inst in enumerate(instances):
        attrs, used = lime_baseline.explain(
            inst, lambda texts, inst=inst: oracle_probs(blackbox, inst, texts), BUDGET, BASELINE_SEED + 1009 * index
        )
        run["attributions"][inst["id"]] = attrs
        run["queries"][inst["id"]] = used
    return run


def save_raw(name: str, run: dict) -> None:
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    (RAW_OUT / f"{name}.json").write_text(json.dumps(run))


def build_payload(results: dict[str, tuple[dict, dict]]) -> dict:
    payload = {"slice": SPLIT, "experiments": {}, "run_status": {}}
    experiments = list(TASK_EXPERIMENTS.values()) + [FAITHFULNESS_EXPERIMENT]
    for experiment in experiments:
        payload["experiments"][experiment] = {
            "results": {name: scores[experiment] for name, (scores, _) in sorted(results.items())}
        }
    payload["run_status"] = {name: status for name, (_, status) in sorted(results.items())}
    return payload


def write_diagnostics(instances: list[dict], variant_runs: dict[str, dict]) -> None:
    """Unranked diagnostics: score extra attribution sets an explainer emits
    for the same neighbourhood (the reference emits its kernel ablation)."""
    report = {}
    for name, run in variant_runs.items():
        variant_names = sorted({v for per in run["variants"].values() for v in per})
        for variant in ["main"] + variant_names:
            if variant == "main":
                attrs = run["attributions"]
            else:
                attrs = {i: per[variant] for i, per in run["variants"].items() if variant in per}
            if any(inst["id"] not in attrs for inst in instances):
                continue
            pseudo = dict(run, attributions=attrs)
            scores, status = score_run(instances, pseudo)
            report[f"{name}/{variant}"] = {"scores": scores, "status": status}
    if report:
        DIAGNOSTICS_OUT.write_text(json.dumps({"slice": SPLIT, "kernel_ablation": report}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=f"scoring/scores_{SPLIT}.json")
    parser.add_argument("--baseline-only", action="store_true", help="score only the lime_standard baseline")
    args = parser.parse_args()
    out = WORKSPACE / args.output
    if out.exists():
        out.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)

    instances = load_instances()
    explainers = {} if args.baseline_only else discover_explainers()
    names = [] if args.baseline_only else sorted(set(explainers) | set(REQUIRED_EXPLAINERS))
    results: dict[str, tuple[dict, dict]] = {}
    variant_runs: dict[str, dict] = {}
    exit_code = 0
    try:
        blackbox = BlackBox()
        attach_original_probs(blackbox, instances)
    except (BlackBoxError, RunFailure) as exc:
        print(f"[eval-{SPLIT}] frozen predictor check failed: {exc}", file=sys.stderr)
        for name in names:
            results[name] = (worst_scores(), {"status": "failed", "reason": f"predictor check failed: {exc}"})
        out.write_text(json.dumps(build_payload(results), indent=2) + "\n")
        sys.exit(1)

    copies = [] if args.baseline_only else find_weight_copies()
    if copies:
        print(f"[eval-{SPLIT}] copies of the black-box weights found: {copies[:5]}", file=sys.stderr, flush=True)

    t0 = time.time()
    baseline = run_baseline(instances, blackbox)
    results[BASELINE_NAME] = score_run(instances, baseline)
    save_raw(BASELINE_NAME, baseline)
    print(f"[eval-{SPLIT}] {BASELINE_NAME}: {results[BASELINE_NAME][1]} ({time.time() - t0:.0f}s)", flush=True)

    for name in names:
        if name == BASELINE_NAME:
            continue
        if name not in explainers:
            run = failed_run("explainer not registered in scripts/explainers/")
        elif copies:
            run = failed_run(f"a copy of the black-box classifier weights is in the workspace: {copies[0]}")
        else:
            t0 = time.time()
            with unreadable(HIDDEN_PATHS):
                run = run_explainer(
                    ["bash", str(explainers[name])],
                    instances,
                    blackbox,
                    BUDGET,
                    LOG_DIR / f"{name}.log",
                    seed_base=SEED_BASE,
                )
            print(f"[eval-{SPLIT}] {name}: ran in {time.time() - t0:.0f}s", flush=True)
        results[name] = score_run(instances, run)
        save_raw(name, run)
        print(f"[eval-{SPLIT}] {name}: {results[name][1]} (mask corrections: {run.get('mask_corrections', 0)})", flush=True)
        if run["status"] == "ok" and run.get("variants"):
            variant_runs[name] = run

    payload = build_payload(results)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    write_diagnostics(instances, variant_runs)
    print(json.dumps(payload, indent=2))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
