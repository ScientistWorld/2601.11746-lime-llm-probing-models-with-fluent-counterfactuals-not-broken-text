"""One-time builder for the hidden test set and the visible train set.

Sources (fetched into eval/test/raw/ by ``bash eval/test/fetch_raw.sh``):
  * SST-2: Stanford Sentiment Treebank PTB trees. Every word of SST carries a
    crowd-sourced sentiment label; the rationale of a sentence is its words
    whose own label has the sentence's polarity. dev -> train, test -> test.
  * HateXplain: posts with three human annotators' labels and token
    rationales. Majority label in {hatespeech, offensive} (the paper drops
    Normal); rationale = tokens marked by at least half of the annotators who
    gave rationales. val -> train, test -> test.
  * CoLA-style syntax: BLiMP minimal pairs (67 paradigms). The unacceptable
    sentence is explained; its rationale is the tokens that differ from the
    acceptable partner (the error location). Odd pair ids -> train, even ->
    test.

Filters follow the paper: only instances the frozen classifier predicts
correctly (for BLiMP: the unacceptable sentence is predicted unacceptable and
its partner acceptable), 6-40 tokens (BLiMP: >= 5), at least one rationale
token and at least three non-rationale tokens. Each split also contains
planted-trigger probes: instances whose oracle answers come from the real
classifier plus a dominant trigger word, used to check that attributions
follow the black box.

Run inside the GPU container: ``python -m eval.test.build_sets``. The outputs
(eval/test/test_set.json, eval/train/train_set.json) are committed; the
builder refuses to overwrite them unless --force is given.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
from pathlib import Path

import numpy as np

from .blackbox import MODELS, BlackBox, planted_probs

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
RAW = HERE / "raw"
TEST_OUT = HERE / "test_set.json"
TRAIN_OUT = WORKSPACE / "eval" / "train" / "train_set.json"

SIZES = {"test": {"scored": 400, "probe": 50}, "train": {"scored": 50, "probe": 20}}
SEED = 20260601
BLIMP_TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']")
LETTER_WORD_RE = re.compile(r"[a-z]+")
PTB_MAP = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}"}


def parse_tree(line: str) -> tuple[int, list[tuple[str, int]]]:
    toks = re.findall(r"\(|\)|[^\s()]+", line)
    pos = 0
    leaves: list[tuple[str, int]] = []

    def node() -> int:
        nonlocal pos
        assert toks[pos] == "("
        pos += 1
        label = int(toks[pos])
        pos += 1
        if toks[pos] != "(":
            word = toks[pos]
            pos += 1
            assert toks[pos] == ")"
            pos += 1
            leaves.append((PTB_MAP.get(word, word), label))
            return label
        while toks[pos] == "(":
            node()
        assert toks[pos] == ")"
        pos += 1
        return label

    root = node()
    return root, leaves


def keep_lengths(tokens: list[str], rationale: list[int], min_len: int = 6) -> bool:
    k = sum(rationale)
    return min_len <= len(tokens) <= 40 and k >= 1 and len(tokens) - k >= 3


def sst_candidates(split_file: str) -> list[dict]:
    out = []
    for i, line in enumerate((RAW / "sst" / split_file).read_text().splitlines()):
        root, leaves = parse_tree(line.strip())
        if root == 2:
            continue
        positive = root > 2
        tokens = [w for w, _ in leaves]
        rationale = [1 if ((lab >= 3) if positive else (lab <= 1)) else 0 for _, lab in leaves]
        if not keep_lengths(tokens, rationale):
            continue
        out.append({
            "task": "sst2",
            "text": " ".join(tokens),
            "tokens": tokens,
            "rationale": rationale,
            "label": "positive" if positive else "negative",
            "group": "positive" if positive else "negative",
            "source": f"sst:{split_file}:{i}",
        })
    return out


def hatexplain_candidates(split: str) -> list[dict]:
    data = json.loads((RAW / "hatexplain" / "dataset.json").read_text())
    division = json.loads((RAW / "hatexplain" / "post_id_divisions.json").read_text())
    out = []
    for post_id in division[split]:
        post = data[post_id]
        votes = collections.Counter(a["label"] for a in post["annotators"]).most_common(1)[0]
        if votes[1] < 2 or votes[0] == "normal":
            continue
        tokens = [t for t in post["post_tokens"]]
        if not tokens or any(not t for t in tokens) or not post["rationales"]:
            continue
        if any(len(r) != len(tokens) for r in post["rationales"]):
            continue
        mean = np.mean(np.array(post["rationales"], dtype=float), axis=0)
        rationale = [1 if v >= 0.5 else 0 for v in mean]
        if not keep_lengths(tokens, rationale):
            continue
        out.append({
            "task": "hatexplain",
            "text": " ".join(tokens),
            "tokens": tokens,
            "rationale": rationale,
            "label": votes[0],
            "group": votes[0],
            "source": f"hatexplain:{post_id}",
        })
    return out


def blimp_candidates(parity: int) -> list[dict]:
    out = []
    for cfg in (RAW / "blimp" / "configs.txt").read_text().split():
        rows = json.loads((RAW / "blimp" / f"{cfg}.json").read_text())["rows"]
        for row in rows:
            r = row["row"]
            if int(r["pair_id"]) % 2 != parity:
                continue
            bad = BLIMP_TOKEN_RE.findall(r["sentence_bad"])
            good = BLIMP_TOKEN_RE.findall(r["sentence_good"])
            matcher = difflib.SequenceMatcher(a=[t.lower() for t in bad], b=[t.lower() for t in good], autojunk=False)
            rationale = [1] * len(bad)
            for block in matcher.get_matching_blocks():
                for j in range(block.a, block.a + block.size):
                    rationale[j] = 0
            if sum(rationale) > 3 or not keep_lengths(bad, rationale, min_len=5):
                continue
            out.append({
                "task": "cola",
                "text": r["sentence_bad"],
                "tokens": bad,
                "rationale": rationale,
                "label": "unacceptable",
                "group": cfg,
                "good_text": r["sentence_good"],
                "source": f"blimp:{cfg}:{r['pair_id']}",
            })
    return out


def classify(blackbox: BlackBox, task: str, cands: list[dict]) -> None:
    names = MODELS[task]["class_names"]
    probs = blackbox.predict(task, [c["text"] for c in cands])
    for cand, row in zip(cands, probs):
        cand["classifier_probs"] = {n: round(float(v), 8) for n, v in zip(names, row)}
        cand["predicted_label"] = names[int(np.argmax(row))]
    if task == "cola":
        good = blackbox.predict(task, [c["good_text"] for c in cands])
        for cand, row in zip(cands, good):
            cand["good_predicted"] = names[int(np.argmax(row))]


def correct(cand: dict) -> bool:
    if cand["predicted_label"] != cand["label"]:
        return False
    if cand["task"] == "cola" and cand.get("good_predicted") != "acceptable":
        return False
    return True


def trigger_choices(cand: dict) -> list[int]:
    words = LETTER_WORD_RE.findall(cand["text"].lower())
    choices = []
    for i, tok in enumerate(cand["tokens"]):
        low = tok.lower()
        if cand["rationale"][i] or not re.fullmatch(r"[a-z]{2,}", low):
            continue
        if words.count(low) == 1:
            choices.append(i)
    return choices


def round_robin(cands: list[dict], rng: random.Random) -> list[dict]:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for cand in cands:
        groups[cand["group"]].append(cand)
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    ordered = []
    while any(groups[k] for k in keys):
        for key in keys:
            if groups[key]:
                ordered.append(groups[key].pop())
    return ordered


def select(cands: list[dict], n_scored: int, n_probe: int, rng: random.Random,
           extra: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Scored instances, then probes from the rest; if the split runs short of
    probe candidates, probes continue from ``extra`` (unused instances of the
    other split, never shared with it)."""
    ordered = round_robin(cands, rng)
    scored = ordered[:n_scored]
    probes = []
    pool = ordered[n_scored:]
    if extra:
        pool = pool + round_robin(extra, rng)
    for cand in pool:
        if len(probes) >= n_probe:
            break
        choices = trigger_choices(cand)
        if not choices:
            continue
        idx = rng.choice(choices)
        cand = dict(cand)
        cand["trigger_index"] = idx
        cand["trigger_word"] = cand["tokens"][idx].lower()
        probes.append(cand)
    if len(scored) < n_scored or len(probes) < n_probe:
        raise SystemExit(f"not enough candidates: {len(scored)} scored / {len(probes)} probes")
    return scored, probes


def finalize(split: str, per_task: dict[str, tuple[list[dict], list[dict]]], rng: random.Random) -> dict:
    instances = []
    for task, (scored, probes) in per_task.items():
        for cand, kind in [(c, "scored") for c in scored] + [(c, "probe") for c in probes]:
            inst = {
                "task": task,
                "kind": kind,
                "text": cand["text"],
                "tokens": cand["tokens"],
                "class_names": MODELS[task]["class_names"],
                "label": cand["label"],
                "predicted_label": cand["predicted_label"],
                "classifier_probs": cand["classifier_probs"],
                "rationale": cand["rationale"],
                "source": cand["source"],
            }
            if kind == "probe":
                inst["trigger_index"] = cand["trigger_index"]
                inst["trigger_word"] = cand["trigger_word"]
                names = inst["class_names"]
                g = planted_probs(np.array([cand["classifier_probs"][n] for n in names]), names.index(cand["predicted_label"]), True)
                assert names[int(np.argmax(g))] == cand["predicted_label"]
            instances.append(inst)
    rng.shuffle(instances)
    for i, inst in enumerate(instances, start=1):
        inst["id"] = f"{split}-{i:04d}"
    stats = collections.Counter((i["task"], i["kind"]) for i in instances)
    return {
        "split": split,
        "budget_note": "queries per instance are fixed by the evaluator",
        "counts": {f"{t}/{k}": n for (t, k), n in sorted(stats.items())},
        "instances": instances,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if TEST_OUT.exists() and TRAIN_OUT.exists() and not args.force:
        print("sets already built; use --force to rebuild")
        return
    blackbox = BlackBox(verify=True)
    sources = {
        "sst2": {"train": sst_candidates("dev.txt"), "test": sst_candidates("test.txt")},
        "hatexplain": {"train": hatexplain_candidates("val"), "test": hatexplain_candidates("test")},
        "cola": {"train": blimp_candidates(1), "test": blimp_candidates(0)},
    }
    report = {}
    ok_by = {}
    for split in ("train", "test"):
        for task in ("sst2", "hatexplain", "cola"):
            cands = sources[task][split]
            classify(blackbox, task, cands)
            ok = [c for c in cands if correct(c)]
            report[f"{split}/{task}"] = {"candidates": len(cands), "correct": len(ok),
                                        "accuracy": round(len(ok) / max(1, len(cands)), 4)}
            if task == "cola":
                report[f"{split}/{task}"]["paradigms_correct"] = len({c["group"] for c in ok})
            ok_by[(split, task)] = ok
    used: set[str] = set()
    for split in ("train", "test"):
        rng = random.Random(f"{SEED}-{split}")
        per_task = {}
        for task in ("sst2", "hatexplain", "cola"):
            extra = None
            if split == "test":
                # Surplus correctly-predicted train-split instances may serve as
                # extra probes only (never scored, never shared with train).
                extra = [c for c in ok_by[("train", task)] if c["source"] not in used]
            per_task[task] = select(ok_by[(split, task)], SIZES[split]["scored"], SIZES[split]["probe"], rng, extra)
            used.update(c["source"] for group in per_task[task] for c in group)
        payload = finalize(split, per_task, rng)
        target = TEST_OUT if split == "test" else TRAIN_OUT
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=1) + "\n")
        print(split, payload["counts"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
