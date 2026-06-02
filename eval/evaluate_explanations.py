"""Evaluate explanation artifacts against token-level rationales."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from data.lime_llm_benchmark import load_examples


FIXED_RATIONALES = {ex.example_id: list(ex.rationales) for ex in load_examples()}


def roc_auc(labels: list[int], scores: list[float]) -> float:
    positives = [s for y, s in zip(labels, scores) if y == 1]
    negatives = [s for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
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
    for i in order:
        if labels[i]:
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
    k = sum(labels)
    if k == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    recovered = sum(labels[i] for i in order[:k])
    return recovered / k


def rationale_ndcg(labels: list[int], scores: list[float]) -> float:
    if not any(labels):
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    def dcg(indices: list[int]) -> float:
        total = 0.0
        for rank, i in enumerate(indices, start=1):
            if labels[i]:
                total += 1.0 / (1.0 if rank == 1 else math.log2(rank + 1))
        return total

    ideal_order = sorted(range(len(labels)), key=lambda i: labels[i], reverse=True)
    ideal = dcg(ideal_order)
    return dcg(order) / ideal if ideal else 0.0


def distractor_attribution_mass(labels: list[int], scores: list[float]) -> float:
    total = sum(abs(score) for score in scores)
    if total == 0:
        return 1.0
    return sum(abs(score) for label, score in zip(labels, scores) if not label) / total


def evaluate_file(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text())
    if payload.get("generator") == "deterministic":
        raise ValueError(
            f"{path} was generated with the deterministic smoke-test infiller; "
            "scored LIME-LLM runs must use the local LLM infiller."
        )
    grouped = defaultdict(lambda: {"labels": [], "scores": []})
    for ex in payload["explanations"]:
        if ex["example_id"] not in FIXED_RATIONALES:
            raise ValueError(f"{ex['example_id']} is not in the fixed evaluation set")
        labels = FIXED_RATIONALES[ex["example_id"]]
        scores = ex["attributions"]
        if len(labels) != len(scores):
            raise ValueError(f"{ex['example_id']} has {len(labels)} labels and {len(scores)} scores")
        group = grouped[ex["dataset"]]
        group["labels"].extend(labels)
        group["scores"].extend(scores)
    return {
        dataset: {
            "roc_auc": round(roc_auc(vals["labels"], vals["scores"]), 6),
            "pr_auc": round(pr_auc(vals["labels"], vals["scores"]), 6),
            "topk_rationale_recall": round(topk_rationale_recall(vals["labels"], vals["scores"]), 6),
            "rationale_ndcg": round(rationale_ndcg(vals["labels"], vals["scores"]), 6),
            "distractor_attribution_mass": round(distractor_attribution_mass(vals["labels"], vals["scores"]), 6),
        }
        for dataset, vals in grouped.items()
    }


def kernel_ablation_result(metrics_by_dataset: dict[str, dict[str, float]]) -> dict[str, float]:
    datasets = ("sst2", "hatexplain", "cola")
    result = {
        f"{dataset}_roc_auc": metrics_by_dataset[dataset]["roc_auc"]
        for dataset in datasets
        if dataset in metrics_by_dataset
    }
    topk = [
        metrics_by_dataset[dataset]["topk_rationale_recall"]
        for dataset in datasets
        if dataset in metrics_by_dataset
    ]
    ndcg = [
        metrics_by_dataset[dataset]["rationale_ndcg"]
        for dataset in datasets
        if dataset in metrics_by_dataset
    ]
    if result:
        result["mean_roc_auc"] = round(sum(result.values()) / len(result), 6)
    if topk:
        result["mean_topk_rationale_recall"] = round(sum(topk) / len(topk), 6)
    if ndcg:
        result["mean_rationale_ndcg"] = round(sum(ndcg) / len(ndcg), 6)
    return result


def canonical_method_name(path: Path, payload: dict) -> str:
    method = str(payload.get("method") or path.parent.name)
    if method == "lime_deletion" or path.parent.name == "lime_deletion":
        return "lime_standard"
    return method


def candidate_primary_artifacts(args: argparse.Namespace) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    explicit = {
        "lime_llm": Path(args.lime_llm),
        "lime_standard": Path(args.lime),
    }
    for name, path in explicit.items():
        if path.exists():
            try:
                payload = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            artifacts[canonical_method_name(path, payload)] = path

    excluded = {
        Path(args.lime_llm_bow),
        Path(args.lime_llm_semantic),
    }
    for path in sorted(Path("outputs").glob("*/explanations.json")):
        if path in excluded:
            continue
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        artifacts.setdefault(canonical_method_name(path, payload), path)
    return artifacts


def generation_efficiency(path: Path) -> dict[str, float] | None:
    payload = json.loads(path.read_text())
    explanations = payload.get("explanations", [])
    if not explanations:
        return None
    has_generation_metadata = payload.get("llm_generation_calls_per_instance") is not None or any(
        "generation_calls" in explanation for explanation in explanations
    )
    if not has_generation_metadata:
        return None
    avg_samples = sum(len(explanation.get("neighborhood", [])) for explanation in explanations) / len(explanations)
    avg_calls = payload.get("llm_generation_calls_per_instance")
    if avg_calls is None:
        avg_calls = sum(float(explanation.get("generation_calls", 0.0)) for explanation in explanations) / len(
            explanations
        )
    return {
        "llm_api_calls_per_instance": round(float(avg_calls), 6),
        "samples_per_explanation": round(avg_samples, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lime-llm", default=os.environ.get("LIME_LLM_OUTPUT", "outputs/lime_llm/explanations.json"))
    parser.add_argument("--lime-llm-bow", default=os.environ.get("LIME_LLM_BOW_OUTPUT", "outputs/lime_llm_bow/explanations.json"))
    parser.add_argument("--lime-llm-semantic", default=os.environ.get("LIME_LLM_SEMANTIC_OUTPUT", "outputs/lime_llm_semantic/explanations.json"))
    parser.add_argument("--lime", default=os.environ.get("LIME_OUTPUT", "outputs/lime_deletion/explanations.json"))
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    primary_files = candidate_primary_artifacts(args)
    by_method = {name: evaluate_file(path) for name, path in primary_files.items()}
    kernel_files = {
        "lime_llm_hybrid": Path(args.lime_llm),
        "lime_llm_bow_kernel": Path(args.lime_llm_bow),
        "lime_llm_embedding_kernel": Path(args.lime_llm_semantic),
    }
    kernel_methods = {name: evaluate_file(path) for name, path in kernel_files.items() if path.exists()}
    experiment_names = {"sst2": "sst2_sentiment", "hatexplain": "hatexplain_toxicity", "cola": "cola_syntax"}
    scores = {"experiments": {}}
    for dataset, experiment in experiment_names.items():
        results = {}
        for method_name, metrics_by_dataset in by_method.items():
            if dataset in metrics_by_dataset:
                results[method_name] = metrics_by_dataset[dataset]
        if results:
            scores["experiments"][experiment] = {"results": results}
    if kernel_methods:
        scores["experiments"]["kernel_ablation"] = {
            "results": {
                name: kernel_ablation_result(metrics_by_dataset)
                for name, metrics_by_dataset in kernel_methods.items()
            }
        }
    generation_results = {
        name: result
        for name, path in primary_files.items()
        if (result := generation_efficiency(path)) is not None
    }
    if generation_results:
        scores["experiments"]["generation_efficiency"] = {
            "results": generation_results
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
