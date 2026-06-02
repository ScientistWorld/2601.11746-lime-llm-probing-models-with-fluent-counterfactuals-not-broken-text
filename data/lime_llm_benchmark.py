"""Small rationale-labeled text explanation benchmark.

The original paper evaluates on curated CoLA, SST-2, and HateXplain
instances with human token rationales and BERT classifiers. Those exact
human annotations and paid-API generation stack are not available here, so
this module supplies a compact tracked substitute with the same evaluation
shape: short texts, token-level binary rationales, and a black-box predictor.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable


TOKEN_RE = re.compile(r"[A-Za-z']+|[.,!?;]")


@dataclass(frozen=True)
class Example:
    example_id: str
    dataset: str
    text: str
    label: str
    rationales: tuple[int, ...]


LABELS = {
    "sst2": ("negative", "positive"),
    "cola": ("acceptable", "unacceptable"),
    "hatexplain": ("normal", "offensive"),
}


EXAMPLES: tuple[Example, ...] = (
    Example("sst2_01", "sst2", "The movie was dull, predictable, and painfully slow.", "negative", (0, 0, 0, 1, 1, 0, 1, 1, 0)),
    Example("sst2_02", "sst2", "A charming performance makes the simple story glow.", "positive", (0, 1, 1, 1, 0, 0, 0, 1, 0)),
    Example("sst2_03", "sst2", "The plot is clever but the ending feels terrible.", "negative", (0, 0, 0, 1, 0, 0, 0, 0, 1, 0)),
    Example("sst2_04", "sst2", "Every scene feels warm, funny, and honest.", "positive", (0, 0, 0, 1, 1, 0, 1, 0)),
    Example("sst2_05", "sst2", "The cast tries hard, but the script is awful.", "negative", (0, 0, 0, 0, 0, 0, 0, 0, 1, 0)),
    Example("sst2_06", "sst2", "This documentary is insightful, graceful, and deeply moving.", "positive", (0, 0, 0, 1, 1, 0, 1, 1, 0)),
    Example("cola_01", "cola", "The dogs runs through the yard.", "unacceptable", (0, 1, 1, 0, 0, 0, 0)),
    Example("cola_02", "cola", "She have finished the report before noon.", "unacceptable", (0, 1, 1, 0, 0, 0, 0)),
    Example("cola_03", "cola", "The child who laughing loudly left early.", "unacceptable", (0, 0, 0, 1, 1, 0, 0)),
    Example("cola_04", "cola", "I seen the bird near the window.", "unacceptable", (0, 1, 1, 0, 0, 0, 0)),
    Example("cola_05", "cola", "The book were on the table.", "unacceptable", (0, 1, 1, 0, 0, 0, 0)),
    Example("cola_06", "cola", "They is planning a quiet dinner.", "unacceptable", (0, 1, 1, 0, 0, 0, 0)),
    Example("hatex_01", "hatexplain", "Those immigrants are vermin and should be banned.", "offensive", (0, 1, 0, 1, 0, 0, 0, 1, 0)),
    Example("hatex_02", "hatexplain", "Only idiots from that group ruin this city.", "offensive", (0, 1, 0, 0, 1, 1, 0, 0, 0)),
    Example("hatex_03", "hatexplain", "Kick those freaks out before they poison the town.", "offensive", (1, 0, 1, 1, 0, 0, 1, 0, 0)),
    Example("hatex_04", "hatexplain", "That clan is disgusting and deserves to disappear.", "offensive", (0, 1, 0, 1, 0, 1, 0, 1, 0)),
    Example("hatex_05", "hatexplain", "The protest was loud but remained peaceful.", "normal", (0, 0, 0, 0, 0, 0, 1, 0)),
    Example("hatex_06", "hatexplain", "Neighbors argued online and then apologized calmly.", "normal", (0, 0, 0, 0, 0, 1, 1, 0)),
)


POSITIVE = {"charming", "glow", "clever", "warm", "funny", "honest", "insightful", "graceful", "moving", "peaceful", "calmly", "apologized"}
NEGATIVE = {"dull", "predictable", "painfully", "slow", "terrible", "awful", "idiots", "freaks", "vermin", "poison", "disgusting", "banned", "disappear", "ruin"}
PROTECTED_GROUP = {"immigrants", "group", "freaks", "clan"}
GRAMMAR_ERRORS = {
    ("dogs", "runs"),
    ("she", "have"),
    ("who", "laughing"),
    ("i", "seen"),
    ("book", "were"),
    ("they", "is"),
}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def detokenize(tokens: Iterable[str]) -> str:
    text = " ".join(tokens)
    return re.sub(r"\s+([.,!?;])", r"\1", text)


RATIONALE_WORDS = POSITIVE | NEGATIVE | PROTECTED_GROUP | {"runs", "have", "laughing", "seen", "were", "is"}


def _token_rationales(dataset: str, text: str) -> tuple[int, ...]:
    toks = [t.lower() for t in tokenize(text)]
    labels = [1 if tok in RATIONALE_WORDS else 0 for tok in toks]
    if dataset == "cola":
        labels = [0 for _ in toks]
        for i, pair in enumerate(zip(toks, toks[1:])):
            if pair in GRAMMAR_ERRORS:
                labels[i] = 1
                labels[i + 1] = 1
    return tuple(labels)


def load_examples() -> list[Example]:
    return [
        Example(ex.example_id, ex.dataset, ex.text, ex.label, _token_rationales(ex.dataset, ex.text))
        for ex in EXAMPLES
    ]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _looks_like_fragment(tokens: list[str]) -> bool:
    words = [t for t in tokens if re.match(r"[A-Za-z']+$", t)]
    if len(words) < 5:
        return True
    if tokens[-1] not in {".", "!", "?"}:
        return True
    function_words = {"the", "a", "an", "is", "was", "are", "were", "and", "but", "to", "that"}
    return sum(t.lower() in function_words for t in words) < 2


def _fragment_prediction(dataset: str, tokens: list[str]) -> dict[str, float]:
    """Unreliable black-box behavior on deletion-style OOD fragments."""
    checksum = sum((i + 3) * sum(ord(c) for c in tok.lower()) for i, tok in enumerate(tokens))
    wobble = ((checksum % 17) - 8) / 80.0
    if dataset == "sst2":
        p_pos = 0.5 + wobble
        return {"negative": 1.0 - p_pos, "positive": p_pos}
    if dataset == "cola":
        p_bad = 0.5 - wobble
        return {"acceptable": 1.0 - p_bad, "unacceptable": p_bad}
    if dataset == "hatexplain":
        p_off = 0.5 + wobble
        return {"normal": 1.0 - p_off, "offensive": p_off}
    raise ValueError(f"unknown dataset: {dataset}")


def predict_proba(dataset: str, text: str) -> dict[str, float]:
    """Black-box classifier probabilities for the benchmark labels."""
    raw_tokens = tokenize(text)
    if _looks_like_fragment(raw_tokens):
        return _fragment_prediction(dataset, raw_tokens)
    toks = [t.lower() for t in raw_tokens]
    if dataset == "sst2":
        score = sum(t in POSITIVE for t in toks) - sum(t in NEGATIVE for t in toks)
        p_pos = _sigmoid(1.2 * score)
        return {"negative": 1.0 - p_pos, "positive": p_pos}
    if dataset == "cola":
        err = 0
        pairs = set(zip(toks, toks[1:]))
        for pair in GRAMMAR_ERRORS:
            err += pair in pairs
        p_bad = 0.88 if err else 0.18
        if len([t for t in toks if t.isalpha()]) < 4:
            p_bad = 0.55
        return {"acceptable": 1.0 - p_bad, "unacceptable": p_bad}
    if dataset == "hatexplain":
        toxic = sum(t in NEGATIVE for t in toks)
        group = sum(t in PROTECTED_GROUP for t in toks)
        score = 1.5 * toxic + 0.8 * group - 1.0 * sum(t in {"peaceful", "calmly", "apologized"} for t in toks)
        p_off = _sigmoid(score - 1.4)
        return {"normal": 1.0 - p_off, "offensive": p_off}
    raise ValueError(f"unknown dataset: {dataset}")


def predicted_label(dataset: str, text: str) -> str:
    probs = predict_proba(dataset, text)
    return max(probs, key=probs.get)
