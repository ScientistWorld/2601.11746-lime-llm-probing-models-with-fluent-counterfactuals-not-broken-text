"""Explainer-side client for the evaluator's black-box oracle.

An explainer is launched by the evaluator with ``ORACLE_FD`` set. It receives
one instance at a time, may query the black box on perturbed texts (each text
counts against the per-instance budget), and must answer with one attribution
score per token (higher = more important for the predicted label). See
``briefing/evaluation.md`` for the message format.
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

    def query(self, texts: list[str]) -> list[dict[str, float]]:
        texts = [str(t) for t in texts]
        if not texts:
            return []
        probs = self.client.query(texts)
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

    def query(self, texts: list[str]) -> list[dict[str, float]]:
        self._send({"type": "query", "texts": texts})
        msg = self._recv()
        if msg is None or msg.get("type") != "probs":
            raise RuntimeError(f"oracle refused query: {msg}")
        return msg["probs"]

    def explain(self, attributions: list[float], variants: dict[str, list[float]] | None = None) -> None:
        payload = {"type": "explanation", "attributions": [float(v) for v in attributions]}
        if variants:
            payload["variants"] = {k: [float(v) for v in vals] for k, vals in variants.items()}
        self._send(payload)
