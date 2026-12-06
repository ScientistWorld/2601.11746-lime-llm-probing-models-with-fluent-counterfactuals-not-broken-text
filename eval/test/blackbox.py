"""Evaluator-owned black-box classifiers and the planted-trigger probe model.

The three BERT-base classifiers are public Hugging Face checkpoints, pinned by
revision in ``scripts/download.sh``. Their weights are verified by SHA-256
before anything is scored, so a swapped or edited predictor cannot be used.
Explainers never receive these models: they only see probabilities returned
by the oracle in ``harness.py``. While an explainer runs, the classifier
directories are unreadable, and a run is refused if a byte-identical copy of
a classifier's weights sits anywhere else in the workspace.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]

MODELS = {
    "sst2": {
        "dir": "data/downloads/bert-base-uncased-SST-2",
        "class_names": ["negative", "positive"],
        "sha256": "a5f7d1b5618ba58907379af830ee895c8800e3b381286b13d07d90aaf204dc40",
    },
    "cola": {
        "dir": "data/downloads/bert-base-uncased-CoLA",
        "class_names": ["unacceptable", "acceptable"],
        "sha256": "daf55ee85f1607a78c851d0e7ff6fc444b421b436cface3bf521478c22d0beb8",
    },
    "hatexplain": {
        "dir": "data/downloads/bert-base-uncased-hatexplain",
        "class_names": ["hatespeech", "normal", "offensive"],
        "sha256": "7939d499f5c2ec887db9c09d9e790f33321686a4993c6b3da7d89db059a7452e",
    },
}
WEIGHTS_FILE = "pytorch_model.bin"
MAX_QUERY_CHARS = 2000
MAX_SEQ_LEN = 128

# Planted-trigger probe model: with the trigger word present the predicted
# class gets PLANT_WEIGHT extra mass; without it the predicted class keeps only
# (1 - PLANT_WEIGHT) of the real classifier's probability. The trigger is the
# single most influential token of a probe instance by construction.
PLANT_WEIGHT = 0.6
_WORD_RE = re.compile(r"[a-z]+")


class BlackBoxError(RuntimeError):
    pass


def classifier_dirs() -> list[Path]:
    return [WORKSPACE / spec["dir"] for spec in MODELS.values()]


def find_weight_copies(skip_top: tuple[str, ...] = (".git", "shared", "eval")) -> list[str]:
    """Workspace files (outside the classifier directories) that are
    byte-identical copies of a pinned classifier weight file."""
    sizes = set()
    for d in classifier_dirs():
        try:
            sizes.add((d / WEIGHTS_FILE).stat().st_size)
        except OSError:
            continue
    pinned = {spec["sha256"] for spec in MODELS.values()}
    originals = {d.resolve() for d in classifier_dirs()}
    found = []
    for root, dirs, files in os.walk(WORKSPACE):
        here = Path(root)
        if here == WORKSPACE:
            dirs[:] = [d for d in dirs if d not in skip_top]
        if here.resolve() in originals:
            dirs[:] = []
            continue
        for name in files:
            path = here / name
            try:
                st = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_size not in sizes:
                continue
            try:
                if sha256_file(path) in pinned:
                    found.append(str(path.relative_to(WORKSPACE)))
            except OSError:
                continue
    return found


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trigger_present(trigger_word: str, text: str) -> bool:
    return trigger_word in _WORD_RE.findall(str(text).lower())


def planted_probs(f_row: np.ndarray, pred_idx: int, present: bool) -> np.ndarray:
    f_row = np.asarray(f_row, dtype=np.float64)
    out = (1.0 - PLANT_WEIGHT) * f_row
    if present:
        out[pred_idx] += PLANT_WEIGHT
        return out
    rest = 1.0 - f_row[pred_idx]
    share = f_row.copy()
    share[pred_idx] = 0.0
    if rest > 1e-12 and share.sum() > 1e-12:
        share = share / share.sum()
    else:
        share = np.full_like(f_row, 1.0 / (len(f_row) - 1))
        share[pred_idx] = 0.0
    return out + PLANT_WEIGHT * share


class BlackBox:
    """Batched probability queries against the fixed task classifiers."""

    def __init__(self, device: str | None = None, verify: bool = True) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.models = {}
        self.tokenizers = {}
        self.class_names = {}
        for task, spec in MODELS.items():
            model_dir = WORKSPACE / spec["dir"]
            weights = model_dir / WEIGHTS_FILE
            if not weights.is_file():
                raise BlackBoxError(f"missing classifier weights: {weights} (run scripts/download.sh)")
            if verify:
                digest = sha256_file(weights)
                if digest != spec["sha256"]:
                    raise BlackBoxError(
                        f"classifier weights for {task} do not match the pinned checkpoint "
                        f"(sha256 {digest} != {spec['sha256']})"
                    )
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
            if model.config.num_labels != len(spec["class_names"]):
                raise BlackBoxError(f"{task} classifier has {model.config.num_labels} labels")
            model.to(device)
            model.eval()
            self.models[task] = model
            self.tokenizers[task] = tokenizer
            self.class_names[task] = list(spec["class_names"])

    def predict(self, task: str, texts: list[str], batch_size: int = 64) -> np.ndarray:
        torch = self.torch
        tokenizer = self.tokenizers[task]
        model = self.models[task]
        # All three checkpoints are uncased; lowercase explicitly because the
        # HateXplain tokenizer config does not.
        clean = [str(t)[:MAX_QUERY_CHARS].lower() for t in texts]
        outputs = []
        with torch.no_grad():
            for start in range(0, len(clean), batch_size):
                batch = clean[start:start + batch_size]
                enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = model(**enc).logits.float()
                outputs.append(torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64))
        if not outputs:
            return np.zeros((0, len(self.class_names[task])))
        return np.concatenate(outputs, axis=0)
