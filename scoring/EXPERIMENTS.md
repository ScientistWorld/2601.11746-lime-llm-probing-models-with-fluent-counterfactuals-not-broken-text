# Experiment Overview

## sst2_sentiment

Tests whether the reproduced explanation system can identify the words that humans judge important for a sentiment classification decision. This is the semantic polarity setting from the paper's main benchmark.

## hatexplain_toxicity

Tests whether the reproduced explanation system can identify token-level evidence for moderation-related classifications. This setting checks whether explanations remain useful when important evidence is socially sensitive and context dependent.

## cola_syntax

Tests whether the reproduced explanation system can identify local grammatical evidence behind an acceptability judgment. This setting stresses short syntactic cues rather than sentiment or toxicity words.

## generation_efficiency

Tests whether the explanation system operates within a compact generation/query budget. This prevents improvements that come only from spending far more generated samples or LLM calls per explained instance.

## kernel_ablation

Tests whether changing only how nearby explanation examples are weighted affects rationale alignment. This experiment helps future agents see whether gains come from better local evidence scoring rather than from changing the task, labels, or classifier.
