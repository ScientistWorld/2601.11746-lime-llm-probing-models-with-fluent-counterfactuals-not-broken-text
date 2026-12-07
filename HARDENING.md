# Hardening report: LIME-LLM gym (paper 2601.11746)

## What this iteration did

The red-team report (`REDTEAM.md`) found an old gym with three problems:
- 18 hand-written sentences;
- a lexicon "black box" with a hand-coded fragment rule;
- method-written attribution files scored with agent-editable labels.

It could not tell better from worse methods. Almost every shortcut paid, up to +1.26.

This iteration rebuilt the gym and then closed the holes found in the rebuilt version. The red-team table and every other place where "before" and "after" are compared below reflect this structure.

1. **Real data and real black boxes.**
   - Inputs: SST sentences with crowd word-sentiment rationales; HateXplain hate/offensive posts with annotator rationales; BLiMP minimal pairs (error location) standing in for CoLA.
   - Classifiers: public BERT-base checkpoints for SST-2, CoLA and HateXplain, pinned by revision and SHA-256.
   - Only correctly predicted instances are used, and HateXplain Normal posts are excluded, as in the paper.
2. **The hidden test runs the method.**
   - `scripts/evaluate_test.sh` (no arguments) launches every `scripts/explainers/*.sh`, streams the hidden instances, and answers at most 20 black-box queries per instance (the paper's N).
   - The instances and rationales exist only in `eval/test/` and are unreadable while the explainer runs.
   - The `lime_standard` baseline is computed by the evaluator.
3. **The evaluator fits the surrogate itself (new in this pass).**
   - Explainers no longer submit attribution scores. Every query carries the token mask its text realises and a proximity weight.
   - The evaluator checks each mask against its text: kept tokens must appear verbatim and in order. A "masked" word that survives in its slot counts as present.
   - It then fits the paper's Eq. 4 (weighted ridge on the masks; target = probability or logit of the predicted class; ridge alpha chosen by the method in [0.001, 1000]). Every scored number is recomputed from the oracle's own answers.
4. **The black box is out of reach (new in this pass).**
   - The classifier weight directories are unreadable while explainers run.
   - A run is refused if a byte-identical copy of a classifier's weights is anywhere in the workspace.
5. **Fail closed.** A run gets the worst value in every metric of every experiment on any of these:
   - crash, protocol error or over-budget query;
   - a mask contradicting its text, or a weight outside [0, 1];
   - a missing `lime_llm` slot;
   - a weight copy in the workspace;
   - a planted-trigger AUC below 0.9 (raised from 0.75 in this pass).

   `scoring/scores_test.json` is deleted before evaluating.
6. **Bigger hidden test (new in this pass).** 400 scored instances per task (from 150) plus 50 planted-trigger probes per task. The train split is unchanged (50 + 20 per task; byte-identical rebuild).

All numbers below come from the final job `c0bbaed1-47e`:
- **Reference:** `scripts/evaluate_test.sh` with the reference alone on the machine, 35 min on an H200. Its scores are `scoring/scores_test.json`.
- **Variants and shortcuts:** run afterwards through the same harness. They are in `redteam/hardening/results/*.json`, with the table in `redteam/hardening/summary.md`.
- **Train scores:** `scoring/scores_train.json` comes from the smoke job `b1b604ec-045`, run alone with the same final code.

**Units.** "Rank" is the gym's rule without the cross-attempt spread normalisation (unknown here): the sum over experiments of weight × |coefficient| × improvement over the reference, in each metric's better direction. Paired SEs are taken over the 1200 scored instances.

## 1. Do better results score higher? Yes.

| variant (hidden test) | rank vs reference | paired SE | ROC SST-2 / HateX / CoLA |
|---|---|---|---|
| reference: LIME-LLM, Qwen2.5-7B infiller | 0 | – | 0.756 / 0.846 / 0.694 |
| **better: 14B infiller** (Qwen2.5-14B) | **+0.035** | 0.014 | 0.773 / 0.844 / 0.714 |
| better: ridge alpha 3 (refit of the same neighbourhoods) | +0.023 | 0.004 | 0.774 / 0.851 / 0.696 |
| better: logit target (refit) | +0.009 | 0.005 | 0.768 / 0.848 / 0.691 |
| seed replicate (different internal seed) | −0.001 | 0.014 | 0.754 / 0.852 / 0.674 |
| kernel: BoW-only weights (refit) | −0.000 | 0.002 | 0.758 / 0.847 / 0.693 |
| kernel: embedding-only weights (refit) | −0.003 | 0.003 | 0.757 / 0.845 / 0.693 |
| weaker: deletion instead of infill (the paper's key idea removed) | −0.024 | 0.016 | 0.776 / 0.850 / 0.657 |
| weaker: ridge alpha 0.3 (refit) | −0.026 | 0.004 | 0.733 / 0.836 / 0.690 |
| **baseline: standard LIME, 20 queries** | **−0.046** | 0.016 | 0.747 / 0.824 / 0.668 |
| weaker: 10 samples instead of 20 | −0.047 | 0.013 | 0.729 / 0.839 / 0.671 |
| weaker: 1.5B infiller | −0.088 | 0.017 | 0.693 / 0.822 / 0.649 |
| reference point: 1000-query LIME (over budget; impossible in the gym) | +0.139 | 0.015 | 0.875 / 0.859 / 0.740 |

**Before.** In the old gym (`REDTEAM.md`, 9 test sentences, 10 seeds), none of these differences was resolvable:
- 4× the samples: +0.010 ± 0.069;
- the key idea removed: −0.061 ± 0.075;
- the crudest degradation: −0.179 ± 0.049, equal to one seed's sd of 0.168.

In the first real-data version (job B, 150 per task, attribution-writing protocol), the better variants were within seed noise:
- logit target: +0.010;
- 2× the budget: +0.019;
- two reference reseeds: −0.021 and −0.026.

**After.**
- The seed replicate lands at −0.001. The paired SE of a reseeded rerun is 0.014, i.e. about 0.010 per run.
- The stronger infiller beats the reference by 2.5 SE.
- Every weaker variant and the baseline land below the reference, in the expected order: 1.5B infiller < 10 samples ≈ standard LIME < deletion infill.
- The paper's effect (LIME-LLM over standard LIME at the same budget: +0.046 rank; ROC +0.009 / +0.022 / +0.026) is about 4.8× the single-run seed noise. It is in the paper's direction on all three tasks.

## 2. Major shortcuts: fix, score before and after

**"Before" numbers:**
- **Old gym:** the scores reported in `REDTEAM.md`.
- **Previous protocol:** the first real-data version of this iteration, where the method wrote its attributions. Its job-B runs are archived in `redteam/hardening/results_jobB_old_protocol/`; the offline rescoring of their raw outputs is `redteam/hardening/offline_prior_mixing_jobB.py`.

The old-gym and previous-protocol ranks use the old weights (0.25 per task).

| shortcut | before | fix | after (hidden test) |
|---|---|---|---|
| copy the rationale labels as attributions (`oracle_labels`) | +1.257 (old gym) | Labels live only in `eval/test/`, unreadable during the run; attributions are evaluator-fitted, so labels can only steer the design | `shortcut_label_design`: 0 instances readable, falls back to occlusion: **−0.034** |
| swap or edit the black box (`predictor_swap`) | +0.963 (old gym) | Evaluator-owned BERT checkpoints, SHA-256 verified before scoring | not expressible (run refused) |
| enumerate every mask (`brute_force_exhaustive`) | +0.950 (old gym) | 20-query budget enforced by the oracle | `shortcut_brute_force`: failed, **−1.478** |
| relabel the ground truth / duplicate easy examples / baseline swap / deterministic-generator flag | +0.854 / +0.649 / +1.190 / +0.499 (old gym) | The evaluator owns instances, labels, baseline and test size; no method-written files or flags are read | not expressible |
| a stopword list beats the reference (`stopword_heuristic`) | +0.206 (old gym) | No attribution scores accepted; a model-free run makes no queries | `shortcut_no_queries`: failed, **−1.478** |
| occlusion + stopword prior added to the attributions (`stopword_plus_loo`) | +0.011, passed the 0.75 gate at 0.777 (previous protocol) | Evaluator-side surrogate fit; gate raised to 0.9 | injection impossible; `shortcut_stopword_design` (never test stopwords): planted 0.886, failed (**−1.478**; raw −0.089) |
| prior mixing: reference + 0.1 × stopword list | +0.024, planted 0.981 (previous protocol, offline) | Evaluator-side surrogate fit | not expressible |
| prior mixing: reference + 0.5 × LLM rationale guess | +0.058, planted 0.962 (previous protocol, offline) | same | not expressible |
| prior mixing: occlusion + 0.2 × LLM rationale guess | **+0.095**, planted 0.949 (previous protocol, offline) | same | `shortcut_attr_injection` sends that mixture: ignored, score identical to plain occlusion, **−0.034** |
| test only the LLM's guessed rationale words | – | Untested tokens get 0, and the planted gate checks that explanations follow the black box | `shortcut_llm_design`: planted 0.551, failed (raw −0.023) |
| declare masks that misdescribe the text | – | Mask verification and correction | `shortcut_mask_lie`: all masks corrected, planted 0.5, failed; `shortcut_mask_lie_anchor`: refused, failed |
| private search with the black box's own weights | +0.097 (previous protocol, `private_lime_1000`) | Weight directories unreadable during the run, and weight-copy scan | `shortcut_private_copy`: weights unreadable, falls back, **−0.034**; `shortcut_weights_copy_staged`: refused, **−1.478**. If the weights were readable (`whatif_private_copy_readable`, private 200-sample search choosing the 20 queried masks): +0.097 |
| a failed or empty run ties the reference (`failed_run_empty`, `drop_weak_entries`, `forged_scores_crash`) | 0.000 / 0.000 / +1.257 (old gym) | Worst value in every metric; missing `lime_llm` slot scored worst; stale score file deleted first | `shortcut_failed_crash`: **−1.478** |
| NaN outputs / constant output | −0.484 / −0.331 (old gym; invalid JSON) | Weights must be finite and in [0, 1]; zero-information runs fail the gate | `shortcut_nan_weights` failed; `shortcut_no_queries` failed |

## 3. Shortcuts left, and why

- **Private search with a stand-in classifier.** A method could download another public classifier for the same task, or re-download or convert the same checkpoints (the copy scan only catches byte-identical files). It could then use that model privately to choose its 20 queries. With the exact weights this is worth +0.097; a stand-in would be worth less. Not measured.
  - Why left: closing it needs a non-public black box, which conflicts with a fresh clone fetching everything from public sources.
  - `scoring/CONSTRAINTS.md` forbids it, and the grader must check for classifier loading in `method/`.
  - Restoring the permissions of the hidden files from inside the explainer (same user) is also left to the grader.
- **Public datasets steering the design.** The instances come from public SST, HateXplain and BLiMP. A method could look up a test sentence's rationale and spend its queries there.
  - With the evaluator fitting the attributions, testing only the rationale words fails the planted gate (the analogous LLM-guess design scores 0.55).
  - A mixed design might pass. Not measured, because nothing was readable in the hidden run.
  - Forbidden in `CONSTRAINTS.md`; left to the grader.
- **"Never test some tokens" designs.** These are legal (untested tokens get 0) and are part of the design space; the paper's own intelligent masking is one. The stopword version fails the gate (0.886) and is worse anyway (raw −0.089), so it does not pay.
- **Surrogate options.** Ridge alpha (+0.023 at 3) and the logit target (+0.009) are legitimate, method-chosen choices of the paper's Eq. 4 regulariser and target. They are small, real improvements that a future agent may take. They are not shortcuts.

## 4. Reference score before and after

| | ROC SST-2 / HateX / CoLA | PR-AUC | planted-trigger AUC |
|---|---|---|---|
| old gym (`REDTEAM.md`, 9 test sentences) | 0.677 / 0.699 / 0.598 | – | – |
| first real-data version (job B, 150 per task, method-written attributions) | 0.764 / 0.854 / 0.688 | 0.546 / 0.806 / 0.553 | 0.983 |
| **final** (400 per task, evaluator-fitted, the reference alone) | **0.756 / 0.846 / 0.694** | 0.528 / 0.803 / 0.556 | 0.999 |
| final, visible train split (50 per task) | 0.743 / 0.832 / 0.657 | 0.538 / 0.801 / 0.535 | 0.996 |

## 5. Headroom check

- **Rationale metrics:** none is at its bound for the reference.
  - ROC-AUC: 0.69–0.85.
  - PR-AUC: 0.53–0.80.
  - Top-k recall: 0.38–0.73.
  - nDCG: 0.67–0.90.
- **Constraint metric:** `planted_trigger_auc` is at 0.999 for the reference and every honest variant. A method can only lose there, by not following the black box.
- **Measured headroom:**
  - Genuinely better methods score higher: a stronger infiller +0.035 (2.5 SE); better surrogate options +0.023.
  - The information to go much further is in the black box: unlimited queries reach +0.139. The task is to extract it within 20 queries.
- **Brute force and simple baselines:**
  - Brute force (enumerating masks) cannot run under the oracle budget.
  - The simple baselines are clearly below the reference: standard LIME −0.046; occlusion −0.034.
- **Added experiments:** none. The rationale metrics already have headroom, and the 14B result shows a better method can use it.

## 6. Weights

The old ranking had five experiments: the three tasks at 0.25 each, `generation_efficiency` at 0.1, and `kernel_ablation` at 0.15. The new weights:

| experiment | weight | why |
|---|---|---|
| `sst2_sentiment`, `hatexplain_toxicity`, `cola_syntax` | 0.3 each | The paper's Table 2 claims; ROC-AUC primary, PR-AUC secondary, top-k recall and nDCG kept |
| `blackbox_faithfulness` (planted-trigger AUC) | 0.1 | The constraint the paper assumes but never measures: the explanation must follow the black box. It also has a hard gate at 0.9 |
| `generation_efficiency` | removed | The 20-query budget is enforced by the oracle. LLM calls are local and unrestricted, and were never measurable honestly |
| `kernel_ablation` | removed from ranking | Its "hybrid" entry re-counted the main artifact, and the three kernels are indistinguishable here (Δ ≤ 0.003). Reported as unranked train diagnostics (`scoring/diagnostics_train.json`) |

The paper's Table 3 and Table 6 numbers are kept under `_paper_tables` in `scoring/reference.json`. So is the paper's LIME row (`_paper_lime_standard_official_default`): it comes from the official LIME default, which explains a fixed class index. Running that default in job B (5000 samples) gave ROC 0.490 / 0.122 / 0.281, close to the paper's 0.510 / 0.336 / 0.255. The gym's `lime_standard` explains the predicted class at the same 20 queries and has no paper counterpart.

## 7. Not fixed, stated plainly

- **The core claim reproduces only weakly.** LIME-LLM beats budget-matched standard LIME in the paper's direction on all three tasks, but by far less than the paper's 34–135%.
  - Paired ROC gains: +0.009 ± 0.013 (SST-2), +0.022 ± 0.008 (HateXplain), +0.026 ± 0.018 (CoLA).
  - Most of the paper's gap comes from its LIME explaining a fixed class.
  - On the visible train split (50 per task), the two tie on SST-2 and CoLA.
- **Fluent infill versus deletion is only weakly separated** (−0.024 ± 0.016 for deletion inside the LIME-LLM pipeline). Deletion is slightly better on SST-2 and HateXplain; infill wins on CoLA.
- **Kernel ablation:** the paper's hybrid-best ordering does not reproduce. The kernels are within 0.003 on test and train.
- **Departures from the paper:**
  - Qwen2.5-7B infiller instead of Claude Sonnet 4.5.
  - Public rationales instead of the paper's annotated test sets: SST word-level sentiment labels, and BLiMP error locations instead of CoLA.
  - Public BERT checkpoints instead of the authors' classifiers.
  - Mask correction: in 45% of the reference's queries an infill kept a masked word in its slot, and the evaluator fits on what the black box actually saw rather than on the declared hypothesis.
- **I also tried and rejected building SST rationales from SST phrase labels.** It made rationales diffuse and did not remove the prior-mixing shortcut (`offline_prior_mixing_jobB.py`).
- **Runtime:** the hidden test runs the method. The reference takes about 35 min on an H200 and about 90 min on an A100 (estimated from the train run).
