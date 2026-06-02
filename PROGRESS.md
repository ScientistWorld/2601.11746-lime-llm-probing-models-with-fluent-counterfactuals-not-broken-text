# Progress

## What Works

Implemented a compact, runnable LIME-LLM reproduction. The method samples binary masks, generates exactly one controlled neutral or boundary infill per mask while preserving anchors, queries a fixed black-box text classifier, applies a hybrid lexical/semantic proximity kernel, and fits a weighted local linear surrogate for token attributions.

Implemented deletion-based LIME as a baseline and an evaluation pipeline that reads artifacts from `outputs/` and writes `scoring/scores.json`.

The packaged pipeline was verified in the compute container by job `5d0b9c97-821` with exit code 0. After a follow-up validator consistency check, deletion-LIME word-fragment handling was corrected, scores were regenerated, and both `python validate.py` and `python validate.py --compare` pass locally. A fresh CPU scheduler validation has been submitted to rerun the packaged reproduction path.

Continuation audit on 2026-06-02 reran `bash scripts/reproduce.sh && python validate.py --compare` successfully. The audit confirmed that the method is paper-specific rather than a generic surrogate, evaluation is independent from `method/`, and scores are regenerated from output artifacts.

Continuation audit found that the earlier `core_claim_plus` claim was too strong. The prior implementation preserved the LIME-LLM shape, but it used hand-written replacement dictionaries and semantic groups, the evaluator trusted method-provided rationale labels, and generation calls were hardcoded. Those issues have been fixed in the current code: evaluation now loads fixed labels from `data/`, generation calls are read from artifacts, boundary masks are biased by a leave-one-out prior, and the submitted method path uses a local open-weight instruction model for infilling plus a dense sentence-embedding kernel.

Scheduler job `c043c567-2a8` loaded the local Qwen infiller and MiniLM embedding model successfully, then failed before producing explanations because the chat-template batch object was passed positionally to `model.generate`. The generation wrapper now renders the chat template to text, tokenizes that text into an `input_ids`/`attention_mask` batch, moves each tensor to the model device, and calls `generate(**encoded)`.

Scheduler job `4032e32a-30c` completed, but did not support the core claim. On SST-2 the corrected local-LLM artifact scored ROC-AUC 0.412879 versus deletion LIME at 0.492424, and the evaluator honestly reported 20 generation calls per instance. Inspection of `outputs/lime_llm/explanations.json` showed that the local model often returned full completed sentences or multiple alternatives rather than the requested delimiter-separated slot replacements; the parser then inserted long sentence fragments into one mask and `"the"` into the remaining masks. The method now uses one batched local generation invocation per explained instance, a stricter slot-only prompt, and a parser that can recover replacements from either delimiter-separated outputs or full-sentence completions by aligning preserved anchor tokens.

Scheduler job `d3fe481f-a4a` completed and fixed the generation-budget constraint: LIME-LLM now reports 1.0 generation call per instance and 20 samples per explanation. The benefit metric still failed, with SST-2 ROC-AUC 0.446970 versus deletion LIME at 0.492424. Output inspection showed two remaining problems: punctuation had been sampled as interpretable features and received high surrogate coefficients, and the previous prompt example contaminated many local generations with repeated `"ordinary"` and `"noticeably"` replacements. The next method revision samples only alphabetic word features, keeps punctuation as fixed anchors with zero attribution, and replaces the copyable example with dataset/label guidance.

Scheduler job `a83d4bb9-9fb` reached `core_claim`. On the focused SST-2 run, local-Qwen LIME-LLM scored ROC-AUC 0.704545 and PR-AUC 0.424264, beating deletion LIME at ROC-AUC 0.492424 and PR-AUC 0.273551. The same artifact reports the paper's generation-budget constraint: 1.0 generation call per instance and 20 samples per explanation.

Scheduler job `3fd0a4df-046` reached `core_claim_plus`. The packaged full reproduction path completed with deletion LIME, LIME-LLM on all tracked task families, BoW and embedding kernel ablations, evaluation, and `validate.py --compare`. LIME-LLM beat deletion LIME on SST-2, HateXplain, and CoLA, while preserving the generation-budget constraint.

Follow-up audit on 2026-06-02 found that `scripts/run.sh` only rescored existing artifacts and that the main score artifact omitted auxiliary metrics declared in `reference.json`. The evaluator now computes those metrics from explanation artifacts, rejects deterministic smoke-test LIME-LLM outputs, and `scripts/run.sh` reruns the full reproduction before validation and train/test scoring.

Final verification on 2026-06-02 found and fixed one scoring-incentive issue: zero-mass explanations are now worst-case for `distractor_attribution_mass` instead of best-case. The main, train, and test score files were regenerated after the fix, download URLs were verified, generated root artifacts were removed from version control, and `python validate.py --compare` passes.

## Results

Current verified local-Qwen results on the tracked scaled benchmark from job `3fd0a4df-046`:

- SST-2 sentiment: LIME-LLM 0.705808 ROC-AUC and 0.418967 PR-AUC vs deletion LIME 0.492424 ROC-AUC and 0.273551 PR-AUC.
- HateXplain toxicity: LIME-LLM 0.642105 ROC-AUC and 0.332723 PR-AUC vs deletion LIME 0.500000 ROC-AUC and 0.316969 PR-AUC.
- CoLA syntax: LIME-LLM 0.696970 ROC-AUC and 0.627585 PR-AUC vs deletion LIME 0.500000 ROC-AUC and 0.318104 PR-AUC.
- Generation efficiency: LIME-LLM uses 1.0 actual local generation call per instance and 20 samples per explanation.
- Kernel ablation: hybrid mean ROC-AUC 0.681628, BoW-only mean ROC-AUC 0.688012, and embedding-only mean ROC-AUC 0.683524.
- Auxiliary ranking metrics are included in `scoring/scores.json`; for the primary LIME-LLM run, top-k rationale recall is 0.444444 on SST-2, 0.266667 on HateXplain, and 0.583333 on CoLA.
- Distractor attribution mass is now worst-case for empty explanations. Under that corrected constraint metric, LIME-LLM scores 0.580104 on SST-2, 0.669341 on HateXplain, and 0.507001 on CoLA; deletion LIME scores 0.717736, 1.000000, and 1.000000 respectively.

Earlier deterministic or malformed-parser scores should not be treated as current results. The corrected evaluator reports actual generation calls from method artifacts and loads fixed rationale labels from `data/`.

## Remaining

The original paper's exact human rationale files, BERT classifiers, and paid Claude/GPT/Gemini generation setup were not available. Higher milestones would require replacing the compact tracked benchmark with larger public rationale datasets and a closer match to the paper's all-mpnet-base-v2 kernel and curated BERT classifiers.

The scaled kernel ablation does not reproduce the paper's exact hybrid-best ordering: all three kernels are close, and BoW-only has the highest mean ROC-AUC in this compact setting. The ablation is still scored for future agents, but the milestone is kept at `core_claim_plus` rather than `secondary_claims`.

## Issues

The markdown and PDF mention an open-source Python package but do not expose a usable URL. A string search found no repository or package link.

Job `c043c567-2a8` exposed an incompatibility between the previous chat-template call and the installed `transformers` generation API. The issue was fixed in `method/lime_llm.py`; no data, model download, or container dependency issue was observed in that job.

Job `4032e32a-30c` exposed a method-quality failure rather than an execution failure: malformed infill parsing produced off-manifold neighborhoods and LIME-LLM underperformed the deletion baseline. The parser and generation batching have been revised; the milestone remains `method_runs` until a new scheduler result demonstrates the core effect.

Job `d3fe481f-a4a` showed a partial fix: generation accounting was correct, but the benefit side remained below baseline.

Job `a83d4bb9-9fb` restored `core_claim` on SST-2 with the corrected word-level mask space and cleaned local-LLM prompt.

Job `3fd0a4df-046` completed the full tracked reproduction suite and restored the core claim across all tracked task families. The scheduler log files were not visible at their reported scratch paths from this workspace, so the result was reviewed through the durable artifacts: `scoring/scores.json` and `python validate.py --compare`.

The next submitted job reruns `scripts/reproduce.sh` from `scripts/run.sh` to verify the hardened evaluator and job script in the compute container.

## Deviations from Paper

The paper used BERT-base classifiers on CoLA, SST-2, and HateXplain with 150 curated human-annotated test instances. This reproduction uses a compact tracked substitute benchmark with the same task families, token-rationale evaluation contract, and black-box classifier interface because the exact curated annotations were unavailable.

The paper used paid LLM APIs for infilling. The corrected submitted path uses a local open-weight Qwen2.5-1.5B-Instruct model as the infiller, preserving the single-mask/single-sample protocol, neutral and boundary infill split, anchor preservation, hybrid kernel, and weighted surrogate without paid API calls or compute-node internet.

The paper used all-mpnet-base-v2 for dense semantic similarity. The corrected submitted path uses the already available all-MiniLM-L6-v2 sentence embedding model as a smaller local substitute.
