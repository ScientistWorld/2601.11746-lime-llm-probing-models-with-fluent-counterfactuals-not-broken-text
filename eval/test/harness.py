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
    {"type": "query", "texts": [str, ...]}         (counts len(texts) queries)
    {"type": "explanation", "attributions": [float per token], "variants": {...}?}

Instances are sent one at a time; the explainer must answer each with exactly
one explanation. Any protocol error, crash, query beyond the per-instance
budget, wrong-length or non-finite attribution vector fails the whole run.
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


def _validate_attributions(values, n_tokens: int) -> list[float]:
    if not isinstance(values, list) or len(values) != n_tokens:
        raise RunFailure(f"attributions must be a list of {n_tokens} numbers")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RunFailure("attributions must be numbers")
        v = float(v)
        if not math.isfinite(v):
            raise RunFailure("attributions must be finite")
        out.append(v)
    return out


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
    return {"status": "failed", "reason": reason, "attributions": {}, "queries": {}, "variants": {}}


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
    result = {"status": "ok", "reason": "", "attributions": {}, "queries": {}, "variants": {}}
    try:
        for index, inst in enumerate(instances):
            _send(wf, instance_message(inst, budget, seed_base + 1009 * index))
            used = 0
            while True:
                msg = _recv(rf)
                if msg is None:
                    raise RunFailure(f"explainer exited before explaining {inst['id']}")
                kind = msg.get("type")
                if kind == "query":
                    texts = msg.get("texts")
                    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                        raise RunFailure("query texts must be a list of strings")
                    if used + len(texts) > budget:
                        raise RunFailure(f"query budget of {budget} exceeded on {inst['id']}")
                    used += len(texts)
                    _send(wf, {"type": "probs", "probs": oracle_probs(blackbox, inst, texts)})
                elif kind == "explanation":
                    attrs = _validate_attributions(msg.get("attributions"), len(inst["tokens"]))
                    result["attributions"][inst["id"]] = attrs
                    result["queries"][inst["id"]] = used
                    variants = msg.get("variants")
                    if isinstance(variants, dict):
                        clean = {}
                        for name, values in variants.items():
                            try:
                                clean[str(name)] = _validate_attributions(values, len(inst["tokens"]))
                            except RunFailure:
                                continue
                        result["variants"][inst["id"]] = clean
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
