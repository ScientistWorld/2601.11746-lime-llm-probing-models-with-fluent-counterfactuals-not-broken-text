"""Explainer-side client for the evaluator's black-box oracle.

An explainer is launched by the evaluator with ``ORACLE_FD`` set. It receives
one instance at a time and may query the black box on perturbed texts (each
text counts against the per-instance budget). Every query text is sent with
the binary token mask it realises (1 = original token kept verbatim, 0 = its
slot replaced or deleted) and a proximity weight in [0, 1]. The explainer
then closes the instance; the evaluator fits the weighted linear surrogate
on the recorded neighbourhood and uses its coefficients as the attributions.
See ``briefing/evaluation.md`` for the message format.
"""

from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass, field


@dataclass
class Instance:
    client: "OracleClient"
    instance_id: str
    task: str
    text: str
    tokens: list[str]
    class_names: list[str]
    predicted_label: str
    original_probs: dict[str, float]
    budget: int
    seed: int
    used: int = field(default=0)

    def query(self, texts: list[str], masks: list[list[int]], weights: list[float],
              variant_weights: dict[str, list[float]] | None = None) -> list[dict[str, float]]:
        texts = [str(t) for t in texts]
        if not texts:
            return []
        probs = self.client.query(texts, masks, weights, variant_weights)
        self.used += len(texts)
        return probs

    @property
    def remaining(self) -> int:
        return self.budget - self.used


class OracleClient:
    def __init__(self) -> None:
        fd = os.environ.get("ORACLE_FD")
        if fd is None:
            raise SystemExit("explainers are launched by the evaluator (scripts/evaluate_train.sh)")
        self.sock = socket.socket(fileno=int(fd))
        self.rf = self.sock.makefile("rb")
        self.wf = self.sock.makefile("wb")

    def _send(self, obj: dict) -> None:
        self.wf.write((json.dumps(obj) + "\n").encode("utf-8"))
        self.wf.flush()

    def _recv(self) -> dict | None:
        line = self.rf.readline()
        if not line:
            return None
        return json.loads(line.decode("utf-8"))

    def instances(self):
        while True:
            msg = self._recv()
            if msg is None or msg.get("type") == "done":
                return
            if msg.get("type") != "instance":
                raise RuntimeError(f"unexpected message {msg.get('type')!r}")
            yield Instance(
                client=self,
                instance_id=msg["instance_id"],
                task=msg["task"],
                text=msg["text"],
                tokens=list(msg["tokens"]),
                class_names=list(msg["class_names"]),
                predicted_label=msg["predicted_label"],
                original_probs=dict(msg["original_probs"]),
                budget=int(msg["budget"]),
                seed=int(msg["seed"]),
            )

    def query(self, texts: list[str], masks: list[list[int]], weights: list[float],
              variant_weights: dict[str, list[float]] | None = None) -> list[dict[str, float]]:
        payload = {
            "type": "query",
            "texts": texts,
            "masks": [[int(v) for v in m] for m in masks],
            "weights": [float(w) for w in weights],
        }
        if variant_weights:
            payload["variant_weights"] = {k: [float(w) for w in v] for k, v in variant_weights.items()}
        self._send(payload)
        msg = self._recv()
        if msg is None or msg.get("type") != "probs":
            raise RuntimeError(f"oracle refused query: {msg}")
        return msg["probs"]

    def explain(self, target: str = "prob", ridge_alpha: float = 1.0, **extra) -> None:
        """Close the current instance. ``target`` ("prob" or "logit") and
        ``ridge_alpha`` choose the surrogate fit; anything else is ignored."""
        payload = {"type": "explanation", "target": target, "ridge_alpha": float(ridge_alpha)}
        payload.update(extra)
        self._send(payload)
