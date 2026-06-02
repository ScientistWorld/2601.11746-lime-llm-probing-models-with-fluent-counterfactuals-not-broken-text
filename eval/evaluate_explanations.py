"""Evaluate explanation artifacts against token-level rationales."""

from __future__ import annotations

import argparse
import json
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


def evaluate_file(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text())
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
    if result:
        result["mean_roc_auc"] = round(sum(result.values()) / len(result), 6)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lime-llm", default="outputs/lime_llm/explanations.json")
    parser.add_argument("--lime-llm-bow", default="outputs/lime_llm_bow/explanations.json")
    parser.add_argument("--lime-llm-semantic", default="outputs/lime_llm_semantic/explanations.json")
    parser.add_argument("--lime", default="outputs/lime_deletion/explanations.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    files = {"lime_llm": Path(args.lime_llm), "lime_standard": Path(args.lime)}
    by_method = {name: evaluate_file(path) for name, path in files.items() if path.exists()}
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
    if "lime_llm" in by_method:
        payload = json.loads(Path(args.lime_llm).read_text())
        explanations = payload["explanations"]
        avg_samples = sum(len(ex["neighborhood"]) for ex in explanations) / len(explanations)
        avg_calls = payload.get("llm_generation_calls_per_instance")
        if avg_calls is None:
            avg_calls = sum(float(ex.get("generation_calls", 0.0)) for ex in explanations) / len(explanations)
        scores["experiments"]["generation_efficiency"] = {
            "results": {
                "lime_llm": {
                    "llm_api_calls_per_instance": round(float(avg_calls), 6),
                    "samples_per_explanation": round(avg_samples, 6),
                }
            }
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
