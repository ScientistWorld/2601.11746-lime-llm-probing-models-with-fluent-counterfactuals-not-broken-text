# LIME-LLM: Probing Models with Fluent Counterfactuals, Not Broken Text

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.11746"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.11746-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.11746](https://arxiv.org/abs/2601.11746) |
|:---|:---|
| **Domain** | NLP Explainability |
| **TL;DR** | The paper improves black-box local text explanations by replacing deletion fragments with controlled fluent counterfactual neighborhoods. |

## Summary

LIME-LLM targets a weakness of text LIME: deleting random tokens creates unnatural fragments that can make black-box classifier responses unreliable. The method samples binary token masks, generates one fluent infill per mask while preserving anchor tokens, and fits a weighted local linear surrogate. The paper evaluates token attributions against human rationales on SST-2, HateXplain, and CoLA. It reports higher ROC-AUC than standard LIME on all three datasets while using 20 generated samples per explanation.

## Problem

How can a black-box text classifier be explained locally with token-level attributions that align with human rationales, while avoiding misleading evidence from unnatural perturbed inputs?

## The paper's method

LIME-LLM replaces deletion-noise neighborhoods in text LIME with controlled fluent perturbations generated from fixed binary token masks.

## Key results of the paper

- Table 2 reports LIME-LLM ROC-AUC of 0.681 on SST-2, 0.627 on HateXplain, and 0.598 on CoLA.
- Standard LIME reports ROC-AUC of 0.510, 0.336, and 0.255 on the same tasks.
- Table 6 reports one batched LLM call per instance for LIME-LLM versus 3,550 total calls for LLiMe on the 150-instance evaluation.
- Table 3 reports locality-kernel ablations for hybrid, BoW-only, and embedding-only proximity.

## Run it

```bash
pip install sciworld
sw research 2601.11746 --mode innovate --agent claude-code
sw evaluate 2601.11746
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

