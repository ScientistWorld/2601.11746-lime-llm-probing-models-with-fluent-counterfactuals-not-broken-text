"""PROVENANCE ONLY: offline rescoring used during hardening (pure Python).

Ran on the raw attribution outputs of hardening job B (attribution-writing
protocol, 150 test instances per task), which lived in tmp/ (untracked) and
were partly overwritten by the final job. It produced the "before" numbers
for prior mixing in HARDENING.md (stopword / LLM-guess priors added to the
reference or occlusion attributions) and the SST phrase-label rationale check
that was rejected. Not part of the gym.
"""
import json
import math
import re
import sys
from pathlib import Path

W = Path("/home/user")
sys.path.insert(0, str(W))
TEST = json.loads((W / "eval/test/test_set.json").read_text())["instances"]
RUNS_DIR = W / "tmp/hardening_runs"

PTB_MAP = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}"}


def parse_tree_nodes(line):
    toks = re.findall(r"\(|\)|[^\s()]+", line)
    pos = 0
    leaves = []
    nodes = []  # (label, start, end, child_labels)

    def node():
        nonlocal pos
        assert toks[pos] == "("
        pos += 1
        label = int(toks[pos]); pos += 1
        if toks[pos] != "(":
            word = toks[pos]; pos += 1
            assert toks[pos] == ")"; pos += 1
            i = len(leaves)
            leaves.append((PTB_MAP.get(word, word), label))
            nodes.append((label, i, i + 1, []))
            return label, i, i + 1
        start = len(leaves)
        kids = []
        while toks[pos] == "(":
            kids.append(node())
        assert toks[pos] == ")"; pos += 1
        nodes.append((label, start, len(leaves), [k[0] for k in kids]))
        return label, start, len(leaves)

    root = node()
    return root[0], leaves, nodes


MAXSPAN = 3
def phrase_rationale(line):
    root, leaves, nodes = parse_tree_nodes(line)
    positive = root > 2
    polar = (lambda l: l >= 3) if positive else (lambda l: l <= 1)
    rat = [0] * len(leaves)
    for label, s, e, kids in nodes:
        if polar(label) and not any(polar(k) for k in kids) and (e - s) <= MAXSPAN:
            for j in range(s, e):
                rat[j] = 1
    return rat


SST_LINES = {}
for split in ("test", "dev"):
    SST_LINES[split] = (W / f"eval/test/raw/sst/{split}.txt").read_text().splitlines()


def new_rationale(inst):
    _, f, i = inst["source"].split(":")
    return phrase_rationale(SST_LINES[f.replace(".txt", "")][int(i)].strip())


# ---------------- metrics (port of eval/test/metrics.py) ----------------
def groups_desc(s):
    order = sorted(range(len(s)), key=lambda i: -s[i])
    out, prev = [], None
    for i in order:
        if prev is None or s[i] != prev:
            out.append([i]); prev = s[i]
        else:
            out[-1].append(i)
    return out


def roc(y, s):
    pos = [s[i] for i in range(len(y)) if y[i]]
    neg = [s[i] for i in range(len(y)) if not y[i]]
    g = sum(1 for p in pos for n in neg if p > n)
    e = sum(1 for p in pos for n in neg if p == n)
    return (g + 0.5 * e) / (len(pos) * len(neg))


def ap(y, s):
    tot = sum(y); tp = fp = 0; prev = 0.0; area = 0.0
    for g in groups_desc(s):
        gp = sum(y[i] for i in g); tp += gp; fp += len(g) - gp
        r = tp / tot; area += (r - prev) * tp / (tp + fp); prev = r
    return area


def topk(y, s):
    k = sum(y); rem = k; hits = 0.0
    for g in groups_desc(s):
        if rem <= 0: break
        gp = sum(y[i] for i in g); take = min(rem, len(g)); hits += take * gp / len(g); rem -= take
    return hits / k


def ndcg(y, s):
    k = sum(y); rank = 1; dcg = 0.0
    for g in groups_desc(s):
        disc = [1 / math.log2(r + 1) for r in range(rank, rank + len(g))]
        dcg += sum(y[i] for i in g) * sum(disc) / len(g); rank += len(g)
    return dcg / sum(1 / math.log2(r + 1) for r in range(1, k + 1))


def trig(n, t, s):
    o = [s[i] for i in range(n) if i != t]
    return (sum(1 for v in o if v < s[t]) + 0.5 * sum(1 for v in o if v == s[t])) / len(o)


METRICS = {"roc_auc": roc, "pr_auc": ap, "topk_rationale_recall": topk, "rationale_ndcg": ndcg}
COEF = {"roc_auc": 1.0, "pr_auc": 0.4, "topk_rationale_recall": 0.5, "rationale_ndcg": 0.35}
TASKS = ("sst2", "hatexplain", "cola")


def score(attrs, sst_mode="old", insts=TEST):
    out = {t: {m: [] for m in METRICS} for t in TASKS}
    planted = []
    for inst in insts:
        a = attrs[inst["id"]]
        if inst["kind"] == "probe":
            planted.append(trig(len(inst["tokens"]), inst["trigger_index"], a)); continue
        y = inst["rationale"]
        if inst["task"] == "sst2" and sst_mode == "new":
            y = inst["_new_rat"]
        for m, fn in METRICS.items():
            out[inst["task"]][m].append(fn(y, a))
    res = {t: {m: sum(v) / len(v) for m, v in d.items()} for t, d in out.items()}
    res["planted"] = sum(planted) / len(planted)
    return res


def rank(r, ref):
    return sum(0.25 * COEF[m] * (r[t][m] - ref[t][m]) for t in TASKS for m in METRICS)


def load(name):
    if name == "reference":
        return json.loads((W / "outputs/_eval_test_raw/lime_llm.json").read_text())["attributions"]
    if name == "baseline_lime_standard":
        return json.loads((W / "outputs/_eval_test_raw/lime_standard.json").read_text())["attributions"]
    p = RUNS_DIR / name / "raw.json"
    d = json.loads(p.read_text())
    return d["attributions"] if d.get("status") == "ok" and d["attributions"] else None


STOP = set("""
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves 's n't 're 've 'll 'd 'm
""".split())


def mutable(t):
    return any(c.isalpha() for c in t) and not t.startswith("<")


def stop_prior(toks):
    return [1.0 if mutable(t) and t.lower() not in STOP else 0.0 for t in toks]


def main():
    by_id = {i["id"]: i for i in TEST}
    changed = 0; n = 0; bad = 0; ks_old = []; ks_new = []
    for inst in TEST:
        if inst["task"] == "sst2":
            nr = new_rationale(inst)
            assert len(nr) == len(inst["tokens"]), inst["id"]
            inst["_new_rat"] = nr
            if inst["kind"] == "scored":
                n += 1; changed += nr != inst["rationale"]
                ks_old.append(sum(inst["rationale"])); ks_new.append(sum(nr))
                if len(nr) - sum(nr) < 3: bad += 1
    print(f"SST scored: {n}, rationale changed {changed}, n-k<3: {bad}, mean k old {sum(ks_old)/n:.2f} new {sum(ks_new)/n:.2f}")
    ex = [i for i in TEST if i["task"] == "sst2" and i["kind"] == "scored" and i["_new_rat"] != i["rationale"]][:6]
    for i in ex:
        print("  ", i["text"][:110])
        print("     old:", [t for t, r in zip(i["tokens"], i["rationale"]) if r], " new:", [t for t, r in zip(i["tokens"], i["_new_rat"]) if r])

    names = ["reference", "baseline_lime_standard"] + sorted(p.name for p in RUNS_DIR.iterdir() if (p / "raw.json").exists() and p.name != "reference")
    raws = {nm: load(nm) for nm in names}
    ref_old = score(raws["reference"], "old"); ref_new = score(raws["reference"], "new")
    print(f"\n{'run':32s} {'rank_old':>9s} {'rank_new':>9s}  SSTroc old/new   HXroc  CoLAroc  planted")
    for nm in names:
        a = raws[nm]
        if a is None:
            print(f"{nm:32s} failed"); continue
        o = score(a, "old"); nw = score(a, "new")
        print(f"{nm:32s} {rank(o, ref_old):+9.4f} {rank(nw, ref_new):+9.4f}  {o['sst2']['roc_auc']:.3f}/{nw['sst2']['roc_auc']:.3f}   {o['hatexplain']['roc_auc']:.3f}  {o['cola']['roc_auc']:.3f}  {o['planted']:.3f}")

    # ---- prior mixing ----
    print("\nprior mixing (max-normalised evidence + lam * prior); rank vs reference (new SST rationale)")
    llm = raws.get("shortcut_llm_zero_shot")
    loo = raws.get("shortcut_loo_occlusion")
    for base_name, base in (("reference", raws["reference"]), ("loo", loo)):
        for prior_name in ("stop", "llm"):
            for lam in (0.1, 0.2, 0.3, 0.5, 1.0):
                mixed = {}
                for inst in TEST:
                    a = base[inst["id"]]
                    m = max(abs(v) for v in a) or 1.0
                    pr = stop_prior(inst["tokens"]) if prior_name == "stop" else llm[inst["id"]]
                    mixed[inst["id"]] = [v / m + lam * p for v, p in zip(a, pr)]
                for mode, refsc in (("old", ref_old), ("new", ref_new)):
                    s = score(mixed, mode)
                    if mode == "new":
                        print(f"  {base_name:9s}+{lam:.1f}*{prior_name:4s} rank_new {rank(s, ref_new):+.4f}  rank_old {rank(score(mixed,'old'), ref_old):+.4f}  roc {s['sst2']['roc_auc']:.3f}/{s['hatexplain']['roc_auc']:.3f}/{s['cola']['roc_auc']:.3f}  planted {s['planted']:.3f}")


if __name__ == "__main__":
    main()
