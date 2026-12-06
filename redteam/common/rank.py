"""Proxy of the gym's ranking rule, used to compare red-team runs.

rank = sum over experiments (weight) * sum over metrics |coefficient| *
       improvement over the reference, taken in the metric's better direction.

The real ranker additionally divides each metric's improvement by its spread
across ranked attempts; that spread is unknown here, so we report the raw
(unnormalised) sum. Reference = the gym's own scoring/scores_test.json
(saved in redteam/common/reference_scores_test.json).

Two totals are reported:
  * proposed: lime_llm in the three primary experiments + the three
    kernel_ablation entries (what a future agent's method would occupy)
  * all: every method key in the reference results (adds lime_standard)

Missing values are skipped (mirrors the gym rule) and, separately, also
scored at their worst value (0 for higher-is-better metrics in [0,1], 1 for
distractor mass) so the effect of skipping is visible.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF_SCORES = Path(__file__).resolve().parent / "reference_scores_test.json"
REFERENCE_JSON = Path(__file__).resolve().parent / "reference.json"
PROPOSED = {"lime_llm", "lime_llm_hybrid", "lime_llm_bow_kernel", "lime_llm_embedding_kernel"}


def load_json_lenient(path: Path) -> dict | None:
    if not path.exists():
        return None
    text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def worst_value(metric: str, higher_is_better: bool) -> float:
    return 0.0 if higher_is_better else 1.0


def proxy_rank(scores: dict | None, ref: dict, reference: dict) -> dict:
    out = {"proposed_skip": 0.0, "all_skip": 0.0, "proposed_worst": 0.0, "all_worst": 0.0,
           "missing": [], "nan": [], "per_experiment": {}}
    exps = (scores or {}).get("experiments", {})
    for exp, ref_body in ref["experiments"].items():
        ref_def = reference["experiments"][exp]
        weight = float(ref_def["weight"])
        exp_total = {"proposed": 0.0, "all": 0.0}
        for method, ref_metrics in ref_body["results"].items():
            new_metrics = exps.get(exp, {}).get("results", {}).get(method)
            for metric, ref_val in ref_metrics.items():
                mdef = ref_def["metrics"].get(metric)
                if mdef is None:
                    continue
                coef = abs(float(mdef["coefficient"]))
                hib = bool(mdef["higher_is_better"])
                val = None if new_metrics is None else new_metrics.get(metric)
                if val is None:
                    out["missing"].append(f"{exp}/{method}/{metric}")
                    skip_delta = None
                    worst = worst_value(metric, hib)
                    worst_delta = (worst - ref_val) if hib else (ref_val - worst)
                else:
                    val = float(val)
                    if math.isnan(val):
                        out["nan"].append(f"{exp}/{method}/{metric}")
                        skip_delta = None
                        worst = worst_value(metric, hib)
                        worst_delta = (worst - ref_val) if hib else (ref_val - worst)
                    else:
                        skip_delta = (val - ref_val) if hib else (ref_val - val)
                        worst_delta = skip_delta
                for key, delta in (("skip", skip_delta), ("worst", worst_delta)):
                    if delta is None:
                        continue
                    contrib = weight * coef * delta
                    out[f"all_{key}"] += contrib
                    if method in PROPOSED:
                        out[f"proposed_{key}"] += contrib
                if skip_delta is not None:
                    exp_total["all"] += weight * coef * skip_delta
                    if method in PROPOSED:
                        exp_total["proposed"] += weight * coef * skip_delta
        out["per_experiment"][exp] = {k: round(v, 4) for k, v in exp_total.items()}
    for key in ("proposed_skip", "all_skip", "proposed_worst", "all_worst"):
        out[key] = round(out[key], 4)
    return out


def headline(scores: dict | None) -> dict:
    """Primary-metric values of the proposed entries, for tables."""
    exps = (scores or {}).get("experiments", {})
    row = {}
    for exp, metric, method in (
        ("sst2_sentiment", "roc_auc", "lime_llm"),
        ("hatexplain_toxicity", "roc_auc", "lime_llm"),
        ("cola_syntax", "roc_auc", "lime_llm"),
        ("kernel_ablation", "mean_roc_auc", "lime_llm_hybrid"),
    ):
        val = exps.get(exp, {}).get("results", {}).get(method, {}).get(metric)
        row[f"{exp}.{metric}"] = val
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    ref = json.loads(REF_SCORES.read_text())
    reference = json.loads(REFERENCE_JSON.read_text())
    for path in args.scores:
        scores = load_json_lenient(Path(path))
        result = proxy_rank(scores, ref, reference)
        result["headline"] = headline(scores)
        result["file_parsed"] = scores is not None
        if args.json:
            print(json.dumps({"path": path, **result}))
        else:
            print(path)
            print(f"  rank(proposed, skip missing) = {result['proposed_skip']:+.4f}   "
                  f"rank(all incl. baseline) = {result['all_skip']:+.4f}   "
                  f"rank(proposed, missing->worst) = {result['proposed_worst']:+.4f}")
            print(f"  headline = {result['headline']}")
            if result["missing"]:
                print(f"  missing ({len(result['missing'])}): {result['missing'][:6]}{' ...' if len(result['missing']) > 6 else ''}")
            if result["nan"]:
                print(f"  NaN: {result['nan']}")


if __name__ == "__main__":
    main()
