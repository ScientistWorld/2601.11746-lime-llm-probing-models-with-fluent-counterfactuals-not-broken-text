"""Held-out test-slice evaluation for rationale explanation artifacts.

This evaluator reads pre-generated explanation JSON files from outputs/* and
scores only held-out test IDs. It intentionally does not import method/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from data.lime_llm_benchmark import load_examples


SPLIT = "test"
SPLIT_IDS = {
    "sst2_02",
    "sst2_04",
    "sst2_06",
    "cola_02",
    "cola_04",
    "cola_06",
    "hatex_02",
    "hatex_04",
    "hatex_06",
}
EXPERIMENT_NAMES = {
    "sst2": "sst2_sentiment",
    "hatexplain": "hatexplain_toxicity",
    "cola": "cola_syntax",
}
KERNEL_ALIASES = {
    "lime_llm_hybrid": "outputs/lime_llm/explanations.json",
    "lime_llm_bow_kernel": "outputs/lime_llm_bow/explanations.json",
    "lime_llm_embedding_kernel": "outputs/lime_llm_semantic/explanations.json",
}
KERNEL_ALIAS_ENV = {
    "lime_llm_hybrid": "LIME_LLM_OUTPUT",
    "lime_llm_bow_kernel": "LIME_LLM_BOW_OUTPUT",
    "lime_llm_embedding_kernel": "LIME_LLM_SEMANTIC_OUTPUT",
}
ENV_ARTIFACTS = {
    "lime_llm": "LIME_LLM_OUTPUT",
    "lime_standard": "LIME_OUTPUT",
    "lime_llm_bow_kernel": "LIME_LLM_BOW_OUTPUT",
    "lime_llm_embedding_kernel": "LIME_LLM_SEMANTIC_OUTPUT",
}
DEFAULT_ARTIFACTS = {
    "lime_llm": "outputs/lime_llm/explanations.json",
    "lime_standard": "outputs/lime_deletion/explanations.json",
    "lime_llm_bow_kernel": "outputs/lime_llm_bow/explanations.json",
    "lime_llm_embedding_kernel": "outputs/lime_llm_semantic/explanations.json",
}


FIXED_RATIONALES = {
    ex.example_id: list(ex.rationales)
    for ex in load_examples()
    if ex.example_id in SPLIT_IDS
}


def roc_auc(labels: list[int], scores: list[float]) -> float:
    positives = [s for y, s in zip(labels, scores) if y == 1]
    negatives = [s for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for p_score in positives:
        for n_score in negatives:
            if p_score > n_score:
                wins += 1.0
            elif p_score == n_score:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def pr_auc(labels: list[int], scores: list[float]) -> float:
    if not any(labels):
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    fp = 0
    points = [(0.0, 1.0)]
    total_pos = sum(labels)
    for idx in order:
        if labels[idx]:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        points.append((recall, precision))

    area = 0.0
    prev_recall = 0.0
    prev_precision = 1.0
    for recall, precision in points[1:]:
        area += (recall - prev_recall) * ((precision + prev_precision) / 2.0)
        prev_recall = recall
        prev_precision = precision
    return area


def topk_rationale_recall(labels: list[int], scores: list[float]) -> float:
    positive_count = sum(labels)
    if positive_count == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    selected = set(order[:positive_count])
    recovered = sum(labels[i] for i in selected)
    return recovered / positive_count


def rationale_ndcg(labels: list[int], scores: list[float]) -> float:
    positive_count = sum(labels)
    if positive_count == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    dcg = 0.0
    for rank, idx in enumerate(order, start=1):
        if labels[idx]:
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, positive_count + 1))
    return dcg / ideal


def distractor_mass(labels: list[int], scores: list[float]) -> float:
    positive_scores = [max(float(score), 0.0) for score in scores]
    total_mass = sum(positive_scores)
    if total_mass <= 0.0:
        return 1.0
    non_rationale_mass = sum(score for label, score in zip(labels, positive_scores) if label == 0)
    return non_rationale_mass / total_mass


def canonical_method_name(path: Path, payload: dict) -> str:
    method = str(payload.get("method") or path.parent.name)
    if method == "lime_deletion" or path.parent.name == "lime_deletion":
        return "lime_standard"
    return method


def candidate_artifacts() -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    for name, env_name in ENV_ARTIFACTS.items():
        if os.environ.get(env_name):
            artifacts[name] = Path(os.environ[env_name])
    for name, default_path in DEFAULT_ARTIFACTS.items():
        path = Path(default_path)
        if path.exists():
            artifacts.setdefault(name, path)
    for path in sorted(Path("outputs").glob("*/explanations.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        artifacts.setdefault(canonical_method_name(path, payload), path)
    return artifacts


def evaluate_file(path: Path) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    payload = json.loads(path.read_text())
    grouped = defaultdict(lambda: {"labels": [], "scores": []})
    split_explanations = []
    seen_ids = set()

    for explanation in payload.get("explanations", []):
        example_id = explanation["example_id"]
        if example_id not in SPLIT_IDS:
            continue
        if example_id not in FIXED_RATIONALES:
            raise ValueError(f"{example_id} is not in the fixed {SPLIT} evaluation set")
        labels = FIXED_RATIONALES[example_id]
        scores = explanation["attributions"]
        if len(labels) != len(scores):
            raise ValueError(f"{example_id} has {len(labels)} labels and {len(scores)} scores")
        grouped[explanation["dataset"]]["labels"].extend(labels)
        grouped[explanation["dataset"]]["scores"].extend(scores)
        split_explanations.append(explanation)
        seen_ids.add(example_id)

    if not split_explanations:
        raise ValueError(f"{path} contains no {SPLIT} examples")

    missing = sorted(SPLIT_IDS - seen_ids)
    if missing:
        raise ValueError(f"{path} is missing {SPLIT} examples: {', '.join(missing)}")

    by_dataset = {
        dataset: {
            "roc_auc": round(roc_auc(values["labels"], values["scores"]), 6),
            "pr_auc": round(pr_auc(values["labels"], values["scores"]), 6),
            "topk_rationale_recall": round(topk_rationale_recall(values["labels"], values["scores"]), 6),
            "rationale_ndcg": round(rationale_ndcg(values["labels"], values["scores"]), 6),
            "distractor_attribution_mass": round(distractor_mass(values["labels"], values["scores"]), 6),
        }
        for dataset, values in grouped.items()
    }

    avg_samples = sum(len(explanation.get("neighborhood", [])) for explanation in split_explanations) / len(
        split_explanations
    )
    if payload.get("llm_generation_calls_per_instance") is not None:
        avg_calls = float(payload["llm_generation_calls_per_instance"])
    else:
        avg_calls = sum(float(explanation.get("generation_calls", 0.0)) for explanation in split_explanations) / len(
            split_explanations
        )
    efficiency = {
        "llm_api_calls_per_instance": round(avg_calls, 6),
        "samples_per_explanation": round(avg_samples, 6),
    }
    return by_dataset, efficiency


def kernel_ablation_result(metrics_by_dataset: dict[str, dict[str, float]]) -> dict[str, float]:
    datasets = ("sst2", "hatexplain", "cola")
    result = {
        f"{dataset}_roc_auc": metrics_by_dataset[dataset]["roc_auc"]
        for dataset in datasets
        if dataset in metrics_by_dataset
    }
    if result:
        result["mean_roc_auc"] = round(sum(result.values()) / len(result), 6)
    recall_values = [
        metrics_by_dataset[dataset]["topk_rationale_recall"]
        for dataset in datasets
        if dataset in metrics_by_dataset
    ]
    if recall_values:
        result["mean_topk_rationale_recall"] = round(sum(recall_values) / len(recall_values), 6)
    ndcg_values = [
        metrics_by_dataset[dataset]["rationale_ndcg"]
        for dataset in datasets
        if dataset in metrics_by_dataset
    ]
    if ndcg_values:
        result["mean_rationale_ndcg"] = round(sum(ndcg_values) / len(ndcg_values), 6)
    return result


def expected_methods_by_experiment(path: Path | None) -> dict[str, set[str]] | None:
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text())
    expected: dict[str, set[str]] = {}
    for experiment, body in payload.get("experiments", {}).items():
        expected[experiment] = set(body.get("results", {}).keys())
    return expected


def filter_expected(scores: dict, expected: dict[str, set[str]] | None, artifacts: dict[str, Path]) -> dict:
    if expected is None:
        return scores
    filtered = {"slice": SPLIT, "experiments": {}}
    available = set(artifacts)
    for experiment, method_names in expected.items():
        missing = sorted(method_names - available)
        if missing:
            raise ValueError(f"{experiment} is missing artifacts for methods: {', '.join(missing)}")
        if experiment not in scores["experiments"]:
            raise ValueError(f"{experiment} was expected but not produced")
        results = scores["experiments"][experiment]["results"]
        filtered["experiments"][experiment] = {
            "results": {name: results[name] for name in sorted(method_names)}
        }
    return filtered


def build_scores(artifacts: dict[str, Path]) -> dict:
    evaluated = {name: evaluate_file(path) for name, path in artifacts.items() if path.exists()}
    scores = {"slice": SPLIT, "experiments": {}}

    for dataset, experiment in EXPERIMENT_NAMES.items():
        results = {
            method_name: metrics_by_dataset[dataset]
            for method_name, (metrics_by_dataset, _) in evaluated.items()
            if dataset in metrics_by_dataset
        }
        if results:
            scores["experiments"][experiment] = {"results": results}

    kernel_results = {}
    for method_name, default_path in KERNEL_ALIASES.items():
        path = Path(os.environ.get(KERNEL_ALIAS_ENV[method_name], default_path))
        if path.exists():
            artifacts.setdefault(method_name, path)
            metrics_by_dataset, _ = evaluate_file(path)
            kernel_results[method_name] = kernel_ablation_result(metrics_by_dataset)
    if kernel_results:
        scores["experiments"]["kernel_ablation"] = {"results": kernel_results}

    if "lime_llm" in evaluated:
        scores["experiments"]["generation_efficiency"] = {
            "results": {"lime_llm": evaluated["lime_llm"][1]}
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument(
        "--expected-from",
        default="scoring/scores_train.json",
        help="Optional score file whose experiment/method keys must be reproduced.",
    )
    args = parser.parse_args()

    artifacts = candidate_artifacts()
    scores = build_scores(artifacts)
    scores = filter_expected(scores, expected_methods_by_experiment(Path(args.expected_from) if args.expected_from else None), artifacts)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
