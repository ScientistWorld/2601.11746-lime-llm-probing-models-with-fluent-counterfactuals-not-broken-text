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


if __name__ == "__main__":
    main()
