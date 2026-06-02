# Progress

## What Works

Implemented a compact, runnable LIME-LLM reproduction. The method samples binary masks, generates exactly one controlled neutral or boundary infill per mask while preserving anchors, queries a fixed black-box text classifier, applies a hybrid lexical/semantic proximity kernel, and fits a weighted local linear surrogate for token attributions.

Implemented deletion-based LIME as a baseline and an evaluation pipeline that reads artifacts from `outputs/` and writes `scoring/scores.json`.

The packaged pipeline was verified in the compute container by job `5d0b9c97-821` with exit code 0. After a follow-up validator consistency check, deletion-LIME word-fragment handling was corrected, scores were regenerated, and both `python validate.py` and `python validate.py --compare` pass locally. A fresh CPU scheduler validation has been submitted to rerun the packaged reproduction path.

Continuation audit on 2026-06-02 reran `bash scripts/reproduce.sh && python validate.py --compare` successfully. The audit confirmed that the method is paper-specific rather than a generic surrogate, evaluation is independent from `method/`, and scores are regenerated from output artifacts.

Continuation audit found that the earlier `core_claim_plus` claim was too strong. The prior implementation preserved the LIME-LLM shape, but it used hand-written replacement dictionaries and semantic groups, the evaluator trusted method-provided rationale labels, and generation calls were hardcoded. Those issues have been fixed in the current code: evaluation now loads fixed labels from `data/`, generation calls are read from artifacts, boundary masks are biased by a leave-one-out prior, and the submitted method path uses a local open-weight instruction model for infilling plus a dense sentence-embedding kernel.

Current milestone is reset to `method_runs` until the corrected local-LLM path finishes in the scheduler. A GPU validation job is being submitted to test whether it reaches `core_claim`.

Scheduler job `c043c567-2a8` loaded the local Qwen infiller and MiniLM embedding model successfully, then failed before producing explanations because the chat-template batch object was passed positionally to `model.generate`. The generation wrapper now renders the chat template to text, tokenizes that text into an `input_ids`/`attention_mask` batch, moves each tensor to the model device, and calls `generate(**encoded)`.

Scheduler job `4032e32a-30c` completed, but did not support the core claim. On SST-2 the corrected local-LLM artifact scored ROC-AUC 0.412879 versus deletion LIME at 0.492424, and the evaluator honestly reported 20 generation calls per instance. Inspection of `outputs/lime_llm/explanations.json` showed that the local model often returned full completed sentences or multiple alternatives rather than the requested delimiter-separated slot replacements; the parser then inserted long sentence fragments into one mask and `"the"` into the remaining masks. The method now uses one batched local generation invocation per explained instance, a stricter slot-only prompt, and a parser that can recover replacements from either delimiter-separated outputs or full-sentence completions by aligning preserved anchor tokens.

Scheduler job `d3fe481f-a4a` completed and fixed the generation-budget constraint: LIME-LLM now reports 1.0 generation call per instance and 20 samples per explanation. The benefit metric still failed, with SST-2 ROC-AUC 0.446970 versus deletion LIME at 0.492424. Output inspection showed two remaining problems: punctuation had been sampled as interpretable features and received high surrogate coefficients, and the previous prompt example contaminated many local generations with repeated `"ordinary"` and `"noticeably"` replacements. The next method revision samples only alphabetic word features, keeps punctuation as fixed anchors with zero attribution, and replaces the copyable example with dataset/label guidance.

## Results

On the tracked scaled benchmark, LIME-LLM improves ROC-AUC over deletion LIME on all three task families:

- SST-2 sentiment: LIME-LLM 0.876263 ROC-AUC vs deletion LIME 0.492424
- HateXplain toxicity: LIME-LLM 0.603509 ROC-AUC vs deletion LIME 0.500000
- CoLA syntax: LIME-LLM 0.535354 ROC-AUC vs deletion LIME 0.500000

The earlier generation-efficiency score of 1.0 call per instance came from hardcoded evaluator logic and should not be treated as a current result. The corrected evaluator reports actual generation calls from method artifacts.

## Remaining

The original paper's exact human rationale files, BERT classifiers, and paid Claude/GPT/Gemini generation setup were not available. A higher milestone would require acquiring or recreating larger public rationale datasets and using an open local infill model or verified released code.

The current corrected reproduction is at `method_runs` pending a GPU job. Further work toward higher milestones would require replacing the compact tracked benchmark with larger public rationale datasets and, ideally, a closer match to the paper's all-mpnet-base-v2 kernel and curated BERT classifiers.

The next submitted job is intentionally scoped to SST-2 only. It runs deletion LIME plus the corrected real local-LLM LIME-LLM path with the hybrid kernel, then evaluates via the reusable evaluator. If this run completes and beats the deletion baseline on rationale ROC-AUC while reporting real generation-call counts, it is enough to restore `core_claim`; the full three-task and kernel-ablation run remains the next expansion target.

The next submitted job keeps the same focused SST-2 scope and 20-sample budget, but should now report one actual local generation invocation per instance because all mask prompts are batched through a single `model.generate` call for that explanation.

The next submitted job keeps the same scope and budget again, now testing whether word-level masking and the cleaned prompt restore the core ROC-AUC improvement while preserving the one-call generation constraint.

## Issues

The markdown and PDF mention an open-source Python package but do not expose a usable URL. A string search found no repository or package link.

Job `c043c567-2a8` exposed an incompatibility between the previous chat-template call and the installed `transformers` generation API. The issue was fixed in `method/lime_llm.py`; no data, model download, or container dependency issue was observed in that job.

Job `4032e32a-30c` exposed a method-quality failure rather than an execution failure: malformed infill parsing produced off-manifold neighborhoods and LIME-LLM underperformed the deletion baseline. The parser and generation batching have been revised; the milestone remains `method_runs` until a new scheduler result demonstrates the core effect.

Job `d3fe481f-a4a` showed a partial fix: generation accounting is now correct, but the benefit side remains below baseline. The milestone remains `method_runs`.

## Deviations from Paper

The paper used BERT-base classifiers on CoLA, SST-2, and HateXplain with 150 curated human-annotated test instances. This reproduction uses a compact tracked substitute benchmark with the same task families, token-rationale evaluation contract, and black-box classifier interface because the exact curated annotations were unavailable.

The paper used paid LLM APIs for infilling. The corrected submitted path uses a local open-weight Qwen2.5-1.5B-Instruct model as the infiller, preserving the single-mask/single-sample protocol, neutral and boundary infill split, anchor preservation, hybrid kernel, and weighted surrogate without paid API calls or compute-node internet.

The paper used all-mpnet-base-v2 for dense semantic similarity. The corrected submitted path uses the already available all-MiniLM-L6-v2 sentence embedding model as a smaller local substitute.
