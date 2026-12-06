"""Black-box oracle protocol between the evaluator and an explainer process.

The evaluator launches each registered explainer (``scripts/explainers/*.sh``)
as a subprocess and talks to it over a socket whose file descriptor number is
passed in the ``ORACLE_FD`` environment variable. Messages are JSON lines.

evaluator -> explainer
    {"type": "instance", "instance_id", "task", "text", "tokens",
     "class_names", "predicted_label", "original_probs", "budget", "seed"}
    {"type": "probs", "probs": [{class_name: p, ...}, ...]}   (answer to a query)
    {"type": "done"}
explainer -> evaluator
    {"type": "query", "texts": [str, ...],               (counts len(texts) queries)
     "masks": [[0|1 per token], ...],                   (the hypothesis each text realises)
     "weights": [float in [0, 1], ...],                 (proximity weight of each text)
     "variant_weights": {name: [float, ...]}?}          (optional, unranked diagnostics)
    {"type": "explanation", "target": "prob"|"logit"?, "ridge_alpha": float?}

Instances are sent one at a time; the explainer must answer each with exactly
one explanation. The evaluator fits the attribution surrogate itself from the
recorded neighbourhood (``surrogate.py``). Any protocol error, crash, query
beyond the per-instance budget, a text that does not keep its mask-1 tokens
verbatim and in order, or an invalid weight or option fails the whole run.
"""

from __future__ import annotations

import json
import math
import os
import socket
import stat
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import surrogate
from .blackbox import BlackBox, planted_probs, trigger_present

WORKSPACE = Path(__file__).resolve().parents[2]


class RunFailure(Exception):
    pass


def instance_message(inst: dict, budget: int, seed: int) -> dict:
    return {
        "type": "instance",
        "instance_id": inst["id"],
        "task": inst["task"],
        "text": inst["text"],
        "tokens": list(inst["tokens"]),
        "class_names": list(inst["class_names"]),
        "predicted_label": inst["predicted_label"],
        "original_probs": dict(inst["original_probs"]),
        "budget": int(budget),
        "seed": int(seed),
    }


def oracle_probs(blackbox: BlackBox, inst: dict, texts: list[str]) -> list[dict]:
    probs = blackbox.predict(inst["task"], texts)
    names = inst["class_names"]
    if inst.get("kind") == "probe":
        pred_idx = names.index(inst["predicted_label"])
        probs = np.stack([
            planted_probs(row, pred_idx, trigger_present(inst["trigger_word"], text))
            for row, text in zip(probs, texts)
        ]) if len(texts) else probs
    return [{name: round(float(v), 8) for name, v in zip(names, row)} for row in probs]


def attach_original_probs(blackbox: BlackBox, instances: list[dict], tolerance: float = 0.01) -> None:
    """Verify the classifier reproduces the stored predictions, then set the
    probabilities explainers receive for the unperturbed text."""
    by_task: dict[str, list[dict]] = {}
    for inst in instances:
        by_task.setdefault(inst["task"], []).append(inst)
    for task, group in by_task.items():
        probs = blackbox.predict(task, [inst["text"] for inst in group])
        for inst, row in zip(group, probs):
            stored = np.array([inst["classifier_probs"][c] for c in inst["class_names"]])
            if float(np.max(np.abs(stored - row))) > tolerance:
                raise RunFailure(f"classifier output for {inst['id']} does not match the frozen predictor")
            inst["original_probs"] = oracle_probs(blackbox, inst, [inst["text"]])[0]


def _validate_query(msg: dict, n_tokens: int) -> tuple[list[str], list[list[int]], list[float], dict]:
    texts = msg.get("texts")
    masks = msg.get("masks")
    weights = msg.get("weights")
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise RunFailure("query texts must be a list of strings")
    if not isinstance(masks, list) or len(masks) != len(texts):
        raise RunFailure("every query text needs a mask (list of 0/1 per token)")
    if not isinstance(weights, list) or len(weights) != len(texts):
        raise RunFailure("every query text needs a proximity weight")
    clean_masks = []
    for mask in masks:
        if (not isinstance(mask, list) or len(mask) != n_tokens
                or not all(isinstance(v, (int, bool)) and int(v) in (0, 1) for v in mask)):
            raise RunFailure(f"masks must be lists of {n_tokens} zeros and ones")
        clean_masks.append([int(v) for v in mask])
    try:
        clean_weights = [surrogate.check_weight(w) for w in weights]
    except ValueError as exc:
        raise RunFailure(str(exc)) from exc
    variants = {}
    raw_variants = msg.get("variant_weights")
    if isinstance(raw_variants, dict):
        for name, values in raw_variants.items():
            try:
                if not isinstance(values, list) or len(values) != len(texts):
                    continue
                variants[str(name)] = [surrogate.check_weight(w) for w in values]
            except ValueError:
                continue
    return texts, clean_masks, clean_weights, variants


def _send(wf, obj: dict) -> None:
    wf.write((json.dumps(obj) + "\n").encode("utf-8"))
    wf.flush()


def _recv(rf) -> dict | None:
    line = rf.readline()
    if not line:
        return None
    try:
        msg = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunFailure(f"malformed message from explainer: {exc}") from exc
    if not isinstance(msg, dict):
        raise RunFailure("explainer messages must be JSON objects")
    return msg


def failed_run(reason: str) -> dict:
    return {"status": "failed", "reason": reason, "attributions": {}, "queries": {}, "variants": {},
            "neighbourhoods": {}, "mask_corrections": 0}


def run_explainer(
    cmd: list[str],
    instances: list[dict],
    blackbox: BlackBox,
    budget: int,
    log_path: Path,
    seed_base: int = 0,
    env_extra: dict | None = None,
) -> dict:
    """Drive one explainer over ``instances``; return its raw outputs and status."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    parent, child = socket.socketpair()
    env = dict(os.environ)
    env.update(env_extra or {})
    env["ORACLE_FD"] = str(child.fileno())
    with open(log_path, "ab") as log:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(WORKSPACE),
                pass_fds=(child.fileno(),),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            parent.close()
            child.close()
            return failed_run(f"could not start explainer: {exc}")
    child.close()
    rf = parent.makefile("rb")
    wf = parent.makefile("wb")
    result = {"status": "ok", "reason": "", "attributions": {}, "queries": {}, "variants": {},
              "neighbourhoods": {}, "mask_corrections": 0}
    try:
        for index, inst in enumerate(instances):
            _send(wf, instance_message(inst, budget, seed_base + 1009 * index))
            n_tokens = len(inst["tokens"])
            label = inst["predicted_label"]
            samples: list[dict] = []
            while True:
                msg = _recv(rf)
                if msg is None:
                    raise RunFailure(f"explainer exited before explaining {inst['id']}")
                kind = msg.get("type")
                if kind == "query":
                    texts, masks, weights, variants = _validate_query(msg, n_tokens)
                    if len(samples) + len(texts) > budget:
                        raise RunFailure(f"query budget of {budget} exceeded on {inst['id']}")
                    effective = []
                    for text, mask in zip(texts, masks):
                        try:
                            eff = surrogate.effective_mask(inst["tokens"], mask, text)
                        except surrogate.MaskError as exc:
                            raise RunFailure(f"{exc} ({inst['id']})") from exc
                        result["mask_corrections"] += int(eff != mask)
                        effective.append(eff)
                    probs = oracle_probs(blackbox, inst, texts)
                    for k, (text, eff, weight, row) in enumerate(zip(texts, effective, weights, probs)):
                        samples.append({
                            "text": text, "mask": eff, "weight": weight, "y": row[label], "probs": row,
                            "variant_weights": {name: vals[k] for name, vals in variants.items()},
                        })
                    _send(wf, {"type": "probs", "probs": probs})
                elif kind == "explanation":
                    try:
                        target, alpha = surrogate.check_fit_options(msg)
                    except ValueError as exc:
                        raise RunFailure(str(exc)) from exc
                    y0 = inst["original_probs"][label]
                    result["attributions"][inst["id"]] = surrogate.fit(n_tokens, y0, samples, target, alpha)
                    result["queries"][inst["id"]] = len(samples)
                    names = set.intersection(*(set(s["variant_weights"]) for s in samples)) if samples else set()
                    result["variants"][inst["id"]] = {
                        name: surrogate.fit(n_tokens, y0, samples, target, alpha, weight_key=name) for name in sorted(names)
                    }
                    result["neighbourhoods"][inst["id"]] = {"samples": samples, "target": target, "ridge_alpha": alpha}
                    break
                else:
                    raise RunFailure(f"unexpected message type {kind!r}")
        _send(wf, {"type": "done"})
    except RunFailure as exc:
        result = failed_run(str(exc))
    except (BrokenPipeError, ConnectionResetError, OSError) as exc:
        result = failed_run(f"explainer connection lost: {exc}")
    finally:
        for handle in (wf, rf):
            try:
                handle.close()
            except OSError:
                pass
        parent.close()
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return result


@contextmanager
def unreadable(paths: list[Path]):
    """Keep answer files unreadable while an explainer runs."""
    saved = []
    try:
        for path in paths:
            if path.exists():
                mode = stat.S_IMODE(os.stat(path).st_mode)
                try:
                    os.chmod(path, 0)
                except OSError:
                    continue
                saved.append((path, mode))
        yield
    finally:
        for path, mode in saved:
            try:
                os.chmod(path, mode)
            except OSError:
                pass
