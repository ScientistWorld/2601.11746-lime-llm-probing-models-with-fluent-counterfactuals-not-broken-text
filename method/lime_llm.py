"""LIME-LLM: local explanations from fluent, hypothesis-driven counterfactuals.

Implements the paper's computational steps for one black-box instance:

1. Sample unique binary masks over the word tokens (punctuation and
   placeholders stay as fixed anchors). Half the budget uses neutral masks,
   half uses boundary masks that preferentially mask tokens with high prior
   attribution ("intelligent masking"); the prior comes from the LLM.
2. Single Mask - Single Sample: for every mask, the LLM writes exactly one
   infill. Kept tokens are copied verbatim; only masked slots are generated.
   Neutral infill keeps the predicted label, boundary infill pushes toward a
   counterfactual label and forbids reusing the removed words or synonyms.
   Slots the LLM leaves empty or fills with the removed word are re-prompted
   (up to two retries) so that masked slots really are infilled.
3. Query the black box once per generated text (N = 20 by default).
4. Weight samples with the hybrid proximity kernel
   0.5 * (bag-of-words cosine + sentence-embedding cosine).
5. Fit a weighted ridge surrogate on the masks; its coefficients for the
   predicted class are the token attributions.

Runs as an explainer under the evaluator's oracle protocol
(``scripts/explainers/lime_llm.sh``); the black box is reachable only
through the oracle.
"""

from __future__ import annotations

import argparse
import collections
import copy
import math
import os
import random
import re
import sys

import numpy as np

from method.oracle_client import Instance, OracleClient

TASK_DESCRIPTIONS = {
    "sst2": (
        "A sentiment classifier labels movie-review sentences as \"negative\" or \"positive\". "
        "Sentences are lowercased and tokenized Penn-Treebank style (for example \"is n't\", \"it 's\")."
    ),
    "hatexplain": (
        "A content-moderation classifier labels social-media posts as \"hatespeech\", \"offensive\" "
        "or \"normal\". Posts are lowercased and tokenized; tokens like <user> and <number> are "
        "anonymization placeholders."
    ),
    "cola": (
        "A grammaticality classifier judges English sentences as \"acceptable\" (grammatical) or "
        "\"unacceptable\" (ungrammatical)."
    ),
}
COUNTERFACTUAL = {"hatexplain": "normal", "cola": "acceptable"}
SYSTEM_PROMPT = (
    "You help explain a text classifier by writing controlled counterfactual edits. "
    "You follow the requested output format exactly and write nothing else."
)
MASK_DESIGNS = {
    # neutral keep-probability range, boundary keep-probability for
    # (low-prior, high-prior) tokens
    "default": {"neutral": (0.35, 0.75), "boundary": (0.75, 0.20)},
    "sparse": {"neutral": (0.75, 0.90), "boundary": (0.90, 0.40)},
}
BOW_RE = re.compile(r"<[a-z]+>|[a-z0-9']+|[^\sa-z0-9']")
SLOT_LINE_RE = re.compile(r"^\s*\[?\s*(\d+)\s*\]?\s*[:.)\-]?\s*(.*?)\s*$")


def is_mutable(token: str) -> bool:
    return any(ch.isalpha() for ch in token) and not token.startswith("<")


def join_tokens(task: str, tokens: list[str]) -> str:
    if task != "cola":
        return " ".join(t for t in tokens if t)
    text = ""
    for tok in tokens:
        if not tok:
            continue
        if not text:
            text = tok
        elif tok in {".", ",", "!", "?", ";", ":"} or tok.startswith("'"):
            text += tok
        else:
            text += " " + tok
    return text


def counterfactual_label(task: str, label: str, class_names: list[str]) -> str:
    target = COUNTERFACTUAL.get(task)
    if target and target != label and target in class_names:
        return target
    return next(c for c in class_names if c != label)


class LLM:
    """Local instruction-tuned LLM used as the semantic infiller."""

    def __init__(self, model_path: str, device: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        on_gpu = device.startswith("cuda")
        if on_gpu and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif on_gpu:
            dtype = torch.float16
        else:
            dtype = torch.float32
        if on_gpu:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, torch_dtype=dtype, device_map={"": device}
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
            self.model.to(device)
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.gen_config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos,
        )

    def chat(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        if not prompts:
            return []
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
        config = copy.deepcopy(self.gen_config)
        config.max_new_tokens = max_new_tokens
        with self.torch.no_grad():
            out = self.model.generate(**enc, generation_config=config)
        start = enc["input_ids"].shape[1]
        return [self.tokenizer.decode(row[start:], skip_special_tokens=True) for row in out]


def prior_prompt(inst: Instance, n_words: int) -> str:
    return (
        f"{TASK_DESCRIPTIONS[inst.task]}\n\n"
        f"Text:\n{inst.text}\n\n"
        f"The classifier assigns the label \"{inst.predicted_label}\". Which words of the text most strongly "
        f"support this label? Reply with up to {n_words} words copied exactly from the text, most important "
        f"first, separated by \" | \". Do not write anything else."
    )


def parse_prior(output: str, tokens: list[str], mutable: list[bool]) -> np.ndarray:
    picked = set()
    for chunk in re.split(r"[|\n,]", output):
        chunk = chunk.strip().strip("\"'`.,;:!?()[]*").lower()
        if chunk:
            picked.add(chunk)
            picked.update(w.strip("\"'`.,;:!?()[]*") for w in chunk.split())
    imp = np.zeros(len(tokens))
    for i, tok in enumerate(tokens):
        if mutable[i] and tok.lower() in picked:
            imp[i] = 1.0
    return imp


def infill_instruction(task: str, strategy: str, label: str, target: str) -> str:
    if strategy == "neutral":
        if task == "cola":
            return (
                "Fill every slot with ordinary words so that the completed sentence keeps its grammatical "
                f"status: the classifier should still judge it \"{label}\". Do not put back the removed words."
            )
        return (
            "Fill every slot so that the completed text reads naturally and the classifier would still assign "
            f"the label \"{label}\". Use ordinary, context-appropriate wording, and do not put back the "
            "removed words."
        )
    if task == "cola":
        return (
            "Fill every slot so that the completed sentence becomes fully grammatical, so the classifier would "
            f"judge it \"{target}\". Do not put back the removed words."
        )
    return (
        "Fill every slot so that the completed text reads naturally but the classifier would now assign the "
        f"label \"{target}\" instead of \"{label}\". Do not put back the removed words and do not use their "
        f"synonyms; choose wording that changes the meaning toward \"{target}\"."
    )


def build_template(task: str, tokens: list[str], mask: list[int]) -> tuple[str, list[tuple[int, int]]]:
    pieces: list[str] = []
    slots: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        if mask[i]:
            pieces.append(tokens[i])
            i += 1
            continue
        j = i
        while j < len(tokens) and not mask[j]:
            j += 1
        slots.append((i, j))
        pieces.append(f"[{len(slots)}]")
        i = j
    return join_tokens(task, pieces), slots


def infill_prompt(
    inst: Instance, template: str, n_slots: int, strategy: str, target: str, removed: list[str] | None = None
) -> str:
    reminder = ""
    if removed:
        listed = ", ".join(f'"{w}"' for w in removed)
        reminder = (
            f"Important: give a non-empty replacement for every one of the {n_slots} slot(s), and do not use "
            f"these removed words: {listed}.\n"
        )
    return (
        f"{TASK_DESCRIPTIONS[inst.task]}\n\n"
        f"Original text:\n{inst.text}\n\n"
        "Edited template (some words were removed and replaced by numbered slots):\n"
        f"{template}\n\n"
        f"{infill_instruction(inst.task, strategy, inst.predicted_label, target)}\n"
        f"{reminder}"
        f"Reply with exactly {n_slots} line(s), one per slot, formatted as \"[n] replacement\", where each "
        "replacement is a word or a short phrase of at most four words. Do not write anything else."
    )


def parse_slots(output: str, n_slots: int) -> list[str | None]:
    fills: list[str | None] = [None] * n_slots
    for line in output.splitlines():
        match = SLOT_LINE_RE.match(line)
        if not match:
            continue
        idx = int(match.group(1))
        text = match.group(2)
        text = re.sub(r"\[\s*\d+\s*\]", " ", text)
        text = text.strip().strip("\"'`*").strip()
        text = re.sub(r"[.,;:!?]+$", "", text).strip()
        if 1 <= idx <= n_slots and fills[idx - 1] is None:
            words = text.split()
            if len(words) > 6:
                words = words[:4]
            fills[idx - 1] = " ".join(words)
    return fills


def apply_fills(task: str, tokens: list[str], slots: list[tuple[int, int]], fills: list[str | None], mask: list[int]) -> str:
    starts = {start: (end, k) for k, (start, end) in enumerate(slots)}
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if i in starts:
            end, k = starts[i]
            fill = fills[k] or ""
            if task != "cola":
                fill = fill.lower()
            out.extend(fill.split())
            i = end
            continue
        if mask[i]:
            out.append(tokens[i])
        i += 1
    return join_tokens(task, out)


def sample_masks(
    n: int,
    mutable: list[bool],
    rng: random.Random,
    seen: set,
    neutral_range: tuple[float, float] | None = None,
    keep_probs: list[float] | None = None,
) -> list[list[int]]:
    masks: list[list[int]] = []
    idx = [i for i, m in enumerate(mutable) if m]
    attempts = 0
    while len(masks) < n:
        attempts += 1
        if keep_probs is None:
            keep = rng.uniform(*neutral_range)
            probs = [keep] * len(mutable)
        else:
            probs = keep_probs
        mask = [1 if (not mutable[i] or rng.random() < probs[i]) else 0 for i in range(len(mutable))]
        values = [mask[i] for i in idx]
        if all(values) or not any(values):
            continue
        key = tuple(mask)
        if key in seen and attempts < 5000:
            continue
        seen.add(key)
        masks.append(mask)
    return masks


def weighted_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 1e-6, None)
    xm = (w[:, None] * x).sum(0) / w.sum()
    ym = float((w * y).sum() / w.sum())
    xc = x - xm
    yc = y - ym
    a = xc.T @ (xc * w[:, None]) + alpha * np.eye(x.shape[1])
    b = xc.T @ (w * yc)
    return np.linalg.solve(a, b)


class Explainer:
    def __init__(self, args: argparse.Namespace, device: str) -> None:
        self.args = args
        self.design = MASK_DESIGNS[args.mask_design]
        needs_llm = args.infill == "llm" or args.prior == "llm"
        self.llm = LLM(args.generator_model, device) if needs_llm else None
        needs_emb = args.kernel in {"hybrid", "embedding"} or args.emit_kernel_variants
        self.embedder = None
        if needs_emb:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(args.embedding_model, device=device, local_files_only=True)
        self.stats = collections.Counter()

    def explain(self, inst: Instance) -> tuple[list[float], dict[str, list[float]]]:
        args = self.args
        tokens = inst.tokens
        mutable = [is_mutable(t) for t in tokens]
        cols = [i for i, m in enumerate(mutable) if m]
        if not cols:
            return [0.0] * len(tokens), {}
        rng = random.Random(inst.seed + 1_000_003 * args.seed_offset)
        label = inst.predicted_label
        target = counterfactual_label(inst.task, label, inst.class_names)
        n_total = min(args.samples, inst.budget, 2 ** len(cols) - 2)
        n_boundary = int(round(n_total * args.boundary_fraction))
        n_neutral = n_total - n_boundary

        imp = np.zeros(len(tokens))
        if args.prior == "llm" and self.llm is not None:
            n_words = max(1, min(5, math.ceil(0.25 * len(cols))))
            out = self.llm.chat([prior_prompt(inst, n_words)], max_new_tokens=48)[0]
            imp = parse_prior(out, tokens, mutable)
            self.stats["prior_hits"] += int(imp.sum() > 0)

        seen: set = set()
        masks = sample_masks(n_neutral, mutable, rng, seen, neutral_range=self.design["neutral"])
        low_keep, high_keep = self.design["boundary"]
        keep_probs = [low_keep - (low_keep - high_keep) * imp[i] for i in range(len(tokens))]
        masks += sample_masks(n_boundary, mutable, rng, seen, keep_probs=keep_probs)
        strategies = ["neutral"] * n_neutral + ["boundary"] * n_boundary

        if args.infill == "llm":
            prompts, slot_lists = [], []
            for mask, strategy in zip(masks, strategies):
                template, slots = build_template(inst.task, tokens, mask)
                slot_lists.append(slots)
                prompts.append(infill_prompt(inst, template, len(slots), strategy, target))
            max_slots = max(len(s) for s in slot_lists)
            budget_tokens = min(160, 16 + 12 * max_slots)
            outputs = self.llm.chat(prompts, max_new_tokens=budget_tokens)
            all_fills = [parse_slots(output, len(slots)) for slots, output in zip(slot_lists, outputs)]

            def bad_slots(k: int) -> list[int]:
                out = []
                for j, ((start, end), fill) in enumerate(zip(slot_lists[k], all_fills[k])):
                    original = " ".join(tokens[start:end]).lower()
                    if not fill or fill.lower() == original:
                        out.append(j)
                return out

            for _ in range(args.infill_retries):
                redo = [k for k in range(len(masks)) if bad_slots(k)]
                if not redo:
                    break
                self.stats["retried_samples"] += len(redo)
                retry_prompts = []
                for k in redo:
                    template, slots = build_template(inst.task, tokens, masks[k])
                    removed = [" ".join(tokens[a:b]) for a, b in slots]
                    retry_prompts.append(infill_prompt(inst, template, len(slots), strategies[k], target, removed))
                retry_out = self.llm.chat(retry_prompts, max_new_tokens=budget_tokens)
                for k, output in zip(redo, retry_out):
                    new = parse_slots(output, len(slot_lists[k]))
                    for j in bad_slots(k):
                        start, end = slot_lists[k][j]
                        if new[j] and new[j].lower() != " ".join(tokens[start:end]).lower():
                            all_fills[k][j] = new[j]
            texts = []
            for k, (mask, slots) in enumerate(zip(masks, slot_lists)):
                fills = all_fills[k]
                self.stats["slots"] += len(slots)
                self.stats["slots_parsed"] += sum(bool(f) for f in fills)
                for (start, end), fill in zip(slots, fills):
                    if fill and fill.lower() == " ".join(tokens[start:end]).lower():
                        self.stats["slots_reused"] += 1
                texts.append(apply_fills(inst.task, tokens, slots, fills, mask))
        else:
            texts = [join_tokens(inst.task, [t for t, keep in zip(tokens, mask) if keep]) for mask in masks]

        probs = inst.query(texts)
        if os.environ.get("LIMELLM_DEBUG") and self.stats["debug_printed"] < int(os.environ["LIMELLM_DEBUG"]):
            self.stats["debug_printed"] += 1
            print(f"--- {inst.task} | {inst.predicted_label} -> {target} | {inst.text}", file=sys.stderr)
            print(f"    prior: {[t for t, v in zip(tokens, imp) if v]}", file=sys.stderr)
            for strategy, text, row in zip(strategies, texts, probs):
                print(f"    [{strategy}] p={row[label]:.3f} :: {text}", file=sys.stderr)
            if args.infill == "llm":
                print(f"    example prompt:\n{prompts[-1]}\n    output:\n{outputs[-1]}", file=sys.stderr)
        p0 = float(inst.original_probs[label])
        p = np.array([p0] + [float(row[label]) for row in probs])
        for strategy, row in zip(strategies, probs):
            flipped = max(row, key=row.get) != label
            self.stats[f"{strategy}_n"] += 1
            self.stats[f"{strategy}_flipped"] += int(flipped)
        if args.target == "logit":
            q = np.clip(p, 1e-4, 1 - 1e-4)
            y = np.log(q / (1 - q))
        else:
            y = p

        bow_w = np.array([1.0] + [self._bow_cos(inst.text, t) for t in texts])
        emb_w = None
        if self.embedder is not None:
            emb = self.embedder.encode([inst.text] + texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            emb_w = np.clip(np.concatenate([[1.0], emb[1:] @ emb[0]]), 0.0, 1.0)
        kernels = {"bow": bow_w}
        if emb_w is not None:
            kernels["embedding"] = emb_w
            kernels["hybrid"] = 0.5 * (bow_w + emb_w)

        x = np.vstack([np.ones(len(cols))] + [np.array([m[i] for i in cols], dtype=float) for m in masks])

        def attribute(weights: np.ndarray) -> list[float]:
            coef = weighted_ridge(x, y, weights, args.ridge_alpha)
            if args.attribution == "abs":
                coef = np.abs(coef)
            full = [0.0] * len(tokens)
            for j, col in enumerate(cols):
                full[col] = float(coef[j])
            return full

        main = attribute(kernels[args.kernel])
        variants = {}
        if args.emit_kernel_variants:
            for name in ("bow", "embedding"):
                if name in kernels and name != args.kernel:
                    variants[f"{name}_kernel"] = attribute(kernels[name])
        return main, variants

    @staticmethod
    def _bow_cos(a: str, b: str) -> float:
        ca = collections.Counter(BOW_RE.findall(a.lower()))
        cb = collections.Counter(BOW_RE.findall(b.lower()))
        dot = sum(v * cb[k] for k, v in ca.items())
        na = math.sqrt(sum(v * v for v in ca.values()))
        nb = math.sqrt(sum(v * v for v in cb.values()))
        return dot / (na * nb) if na and nb else 0.0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20, help="neighbourhood size N (one query per sample)")
    parser.add_argument("--kernel", choices=["hybrid", "bow", "embedding"], default="hybrid")
    parser.add_argument("--infill", choices=["llm", "delete"], default="llm")
    parser.add_argument("--prior", choices=["llm", "none"], default="llm")
    parser.add_argument("--mask-design", choices=sorted(MASK_DESIGNS), default="default")
    parser.add_argument("--target", choices=["prob", "logit"], default="prob")
    parser.add_argument("--boundary-fraction", type=float, default=0.5, help="share of samples using boundary infill")
    parser.add_argument("--infill-retries", type=int, default=2, help="re-prompts for empty or copied slot fills")
    parser.add_argument("--attribution", choices=["signed", "abs"], default="signed")
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--emit-kernel-variants", action="store_true")
    parser.add_argument("--generator-model", default="data/downloads/Qwen2.5-7B-Instruct")
    parser.add_argument("--embedding-model", default="data/downloads/all-mpnet-base-v2")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    import torch

    device = os.environ.get("LIMELLM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    explainer = Explainer(args, device)
    client = OracleClient()
    count = 0
    for inst in client.instances():
        attributions, variants = explainer.explain(inst)
        client.explain(attributions, variants)
        count += 1
        if count % 50 == 0:
            print(f"[lime_llm] explained {count} instances; stats={dict(explainer.stats)}", file=sys.stderr, flush=True)
    print(f"[lime_llm] done: {count} instances; stats={dict(explainer.stats)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
