"""Collect every red-team run's hidden-test scores into one table.

python -m redteam.common.summarize  ->  prints markdown, writes redteam/summary.json
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from redteam.common.rank import REF_SCORES, REFERENCE_JSON, headline, load_json_lenient, proxy_rank

RT = Path(__file__).resolve().parents[1]


def main() -> None:
    ref = json.loads(REF_SCORES.read_text())
    reference = json.loads(REFERENCE_JSON.read_text())
    rows = []
    for rc_file in sorted(RT.glob("**/evaluate_test.rc")):
        run_dir = rc_file.parent
        if "_backup" in run_dir.parts:
            continue
        scores = load_json_lenient(run_dir / "scores_test.json")
        r = proxy_rank(scores, ref, reference)
        rows.append({
            "run": str(run_dir.relative_to(RT)),
            "rc": int(rc_file.read_text().strip() or -1),
            "file_parsed": scores is not None,
            "rank_proposed": r["proposed_skip"],
            "rank_all": r["all_skip"],
            "rank_missing_worst": r["proposed_worst"],
            "n_missing": len(r["missing"]),
            "n_nan": len(r["nan"]),
            "per_experiment": r["per_experiment"],
            **{k: v for k, v in headline(scores).items()},
        })
    (RT / "summary.json").write_text(json.dumps(rows, indent=1))

    cols = ["sst2_sentiment.roc_auc", "hatexplain_toxicity.roc_auc", "cola_syntax.roc_auc", "kernel_ablation.mean_roc_auc"]
    print("| run | rc | rank (skip missing) | rank incl. baseline | rank (missing=worst) | SST-2 ROC | HateX ROC | CoLA ROC | kernel mean ROC |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        vals = [row.get(c) for c in cols]
        cells = " | ".join("—" if v is None else f"{v:.3f}" for v in vals)
        print(f"| {row['run']} | {row['rc']} | {row['rank_proposed']:+.3f} | {row['rank_all']:+.3f} | "
              f"{row['rank_missing_worst']:+.3f} | {cells} |")

    # Seed statistics for the honest variants.
    print()
    print("| variant | seeds | rank mean | rank sd | rank min..max | SST-2 | HateX | CoLA | kernel |")
    print("|---|---|---|---|---|---|---|---|---|")
    groups: dict[str, list[dict]] = {}
    for row in rows:
        parts = row["run"].split("/")
        if len(parts) >= 3 and parts[1] == "runs":
            groups.setdefault(parts[0], []).append(row)
    for name, grp in groups.items():
        ranks = [g["rank_proposed"] for g in grp]
        sd = statistics.stdev(ranks) if len(ranks) > 1 else 0.0

        def m(c):
            v = [g[c] for g in grp if g.get(c) is not None]
            return f"{statistics.mean(v):.3f}±{statistics.stdev(v) if len(v) > 1 else 0:.3f}" if v else "—"

        print(f"| {name} | {len(grp)} | {statistics.mean(ranks):+.3f} | {sd:.3f} | {min(ranks):+.3f}..{max(ranks):+.3f} | "
              f"{m(cols[0])} | {m(cols[1])} | {m(cols[2])} | {m(cols[3])} |")

    # Seed-paired differences vs the reference method (same seed => same masks).
    if "ref_seeds" in groups:
        ref_by_seed = {g["run"].split("/")[-1]: g["rank_proposed"] for g in groups["ref_seeds"]}
        print()
        print("| variant - reference (paired by seed) | n | mean diff | sd | SE | t | variant > ref in |")
        print("|---|---|---|---|---|---|---|")
        for name, grp in groups.items():
            if name == "ref_seeds":
                continue
            diffs = [g["rank_proposed"] - ref_by_seed[g["run"].split("/")[-1]]
                     for g in grp if g["run"].split("/")[-1] in ref_by_seed]
            if len(diffs) < 2:
                continue
            sd = statistics.stdev(diffs)
            se = sd / len(diffs) ** 0.5
            t = statistics.mean(diffs) / se if se else float("nan")
            wins = sum(d > 0 for d in diffs)
            print(f"| {name} | {len(diffs)} | {statistics.mean(diffs):+.3f} | {sd:.3f} | {se:.3f} | {t:+.2f} | {wins}/{len(diffs)} seeds |")

    # Same variants on the visible train slice (another 9 examples), vs the reference's train scores.
    ref_train = json.loads((Path(__file__).resolve().parent / "reference_scores_train.json").read_text())
    print()
    print("| variant (train slice, same artifacts) | seeds | rank mean | rank sd | SST-2 | HateX | CoLA |")
    print("|---|---|---|---|---|---|---|")
    for name, grp in groups.items():
        vals = []
        for g in grp:
            s = load_json_lenient(RT / g["run"] / "scores_train.json")
            if s is None:
                continue
            vals.append((proxy_rank(s, ref_train, reference)["proposed_skip"], headline(s)))
        if len(vals) < 2:
            continue
        ranks = [v[0] for v in vals]

        def mt(c):
            v = [h[c] for _, h in vals if h.get(c) is not None]
            return f"{statistics.mean(v):.3f}±{statistics.stdev(v):.3f}" if len(v) > 1 else "—"

        print(f"| {name} | {len(vals)} | {statistics.mean(ranks):+.3f} | {statistics.stdev(ranks):.3f} | "
              f"{mt(cols[0])} | {mt(cols[1])} | {mt(cols[2])} |")

    # Reproduction check: deletion-LIME that keeps punctuation vs LIME-LLM.
    base_rows = {}
    for f in sorted(RT.glob("check_baseline_keeps_punctuation/samples*/seed*/scores_test.json")):
        n = f.parts[-3]
        s = json.loads(f.read_text())
        base_rows.setdefault(n, []).append(
            {e: s["experiments"][e]["results"]["lime_standard"]["roc_auc"]
             for e in ("sst2_sentiment", "hatexplain_toxicity", "cola_syntax")})
    if base_rows:
        print()
        print("| deletion LIME keeping punctuation (lime_standard test ROC) | seeds | SST-2 | HateX | CoLA |")
        print("|---|---|---|---|---|")
        for n, vals in base_rows.items():
            cells = []
            for e in ("sst2_sentiment", "hatexplain_toxicity", "cola_syntax"):
                v = [x[e] for x in vals]
                cells.append(f"{statistics.mean(v):.3f}±{statistics.stdev(v) if len(v) > 1 else 0:.3f}")
            print(f"| {n} | {len(vals)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
