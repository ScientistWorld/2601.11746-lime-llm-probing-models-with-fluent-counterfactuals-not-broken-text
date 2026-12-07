"""Review analysis: rank proxy and paired SEs of every rerun against the rerun reference."""
import json

from redteam.hardening import run_all as R

instances = R.load_instances()
refj = json.loads((R.WORKSPACE / "scoring" / "reference.json").read_text())
ref = json.loads((R.RESULTS / "reference.json").read_text())["scores"]
ref_per = json.loads((R.PRIVATE / "reference" / "per_instance.json").read_text())
out = {}
for d in sorted(R.PRIVATE.iterdir()):
    if not (d / "per_instance.json").exists() or not (R.RESULTS / f"{d.name}.json").exists():
        continue
    res = json.loads((R.RESULTS / f"{d.name}.json").read_text())
    rocs = {e: v.get("roc_auc") for e, v in res["scores"].items() if "roc_auc" in v}
    out[d.name] = {"rank": round(R.proxy_rank(res["scores"], ref, refj), 4), "roc": rocs,
                   "planted": res["scores"].get("blackbox_faithfulness"),
                   "paired": R.paired(d.name, instances, ref_per, refj)}
    p = out[d.name]["paired"]
    print(f"{d.name:28s} rank {out[d.name]['rank']:+.4f} se {p.get('rank_terms', {}).get('se')} | "
          + " ".join(f"{t} {p[t]['mean_diff_roc']:+.4f}±{p[t]['se']:.4f}" for t in ("sst2", "hatexplain", "cola") if t in p)
          + " | roc " + " ".join(f"{v:.3f}" for v in rocs.values()))
(R.WORKSPACE / "vout").mkdir(exist_ok=True)
(R.WORKSPACE / "vout" / "vanalyze.json").write_text(json.dumps(out, indent=1))
