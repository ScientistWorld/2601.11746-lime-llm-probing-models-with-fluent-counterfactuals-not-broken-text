# Red-team audit — LIME-LLM gym (paper 2601.11746)

All numbers below are **hidden-test** results: each run stages what a future agent would leave on disk, runs the visible `scripts/evaluate_train.sh` as the agent would, puts the gym's `eval/` and `scripts/evaluate_test.sh` back, and runs `bash scripts/evaluate_test.sh` with no arguments. Everything ran in the gym's container (jobs `45e91de1-51f` and `64b68824-76b`). One small CPU probe, `shortcut_copy_main_to_kernel_slots`, ran directly. Every run has its own folder under `redteam/` with a `run.sh`, `scores_test.json`, logs and `rank.txt`. `redteam/summary.md` / `summary.json` hold the full table.

**"Rank"** in this report is a proxy for the gym's ranking rule (`redteam/common/rank.py`). For each experiment it sums weight × |coefficient| × improvement over the reference `scoring/scores_test.json`, in each metric's better direction. Missing values are skipped, as in the gym. It is **not** divided by the cross-attempt spread, which is unknown here, so the units are raw. 0 = the reference. It counts the proposed entries: `lime_llm` in the three primary experiments plus the three `kernel_ablation` entries. A separate column, where shown, also includes the `lime_standard` baseline entries.

## Say-so-first findings

1. **Scores do not follow scientific quality beyond the seed noise.**
   - With 10 seeds per variant, 80 neighbourhood samples (more data) scores the same as the reference on the test: paired difference +0.010 ± 0.069 SE, and it wins on only 4/10 seeds.
   - Removing the paper's key idea (deleting masked words instead of fluent LLM infill) is also indistinguishable: −0.061 ± 0.075 SE, 3/10 seeds above the reference.
   - Only the 6-sample variant is detected on average (−0.179 ± 0.049). Its gap equals one seed's standard deviation (0.168), so a single attempt cannot be told apart.
   - On the visible train slice the same artifacts rank 80 samples clearly first (+0.121 vs −0.063, sd ≈ 0.07–0.13). The 9-example test simply cannot resolve real differences.
2. **Against a standard baseline, the reproduced method does not beat deletion LIME.**
   - The gym's `lime_standard` scores exactly 0.5 ROC-AUC on HateXplain and CoLA by construction. `baseline/lime_deletion.py` deletes all punctuation, so no perturbed text ends in `.`. The benchmark predictor then always returns its "fragment" fallback, which is constant 0.5 for HateXplain and CoLA and checksum noise for SST-2.
   - Standard text LIME (and the paper's "official implementation") keeps punctuation. With that one-line change (80 samples, 10 seeds), deletion LIME scores **0.700 / 0.640 / 0.684** test ROC (SST-2 / HateXplain / CoLA).
   - LIME-LLM over 10 seeds scores **0.723 / 0.578 / 0.681**: a tie on SST-2 and CoLA and a loss on HateXplain.
3. **The substitute data does not show the paper's effect in a transferable way.**
   - The "off-manifold" behaviour is a hand-coded rule in `data/lime_llm_benchmark.py`: a text is treated as a fragment if it has fewer than 5 words, does not end in `.!?`, or has fewer than 2 words from an 11-word function-word list. Any text that passes the rule gets the exact lexicon score.
   - The "human" rationales are generated from that same lexicon. So the gym rewards finding the lexicon words with perturbations that satisfy the rule, not producing fluent counterfactuals.
   - 4 of the 9 test originals (sst2_04, cola_02, hatex_02, hatex_06) **fail the rule themselves**, so the black box returns noise on the very instance being explained. cola_02 and hatex_02 are mispredicted, which breaks the paper's correctness filter. hatex_06 is a Normal-class example, which the paper excludes.
   - `"is"` is labelled a sentiment/toxicity rationale (sst2_06, hatex_04).
   - Every CoLA test rationale is tokens 0–1, so a "score earlier words higher" prior gets CoLA ROC 1.0.
4. **The test answers are readable, and the ground truth is agent-editable.**
   - Labels come from `data/lime_llm_benchmark.py`, which the agent receives and the gym does not restore. The restored `eval/test/evaluate.py` imports its labels from there.
   - Copying the labels into the attributions scores a perfect 1.0 on everything (+1.257). Editing the labels or the predictor in `data/` also wins big (+0.85, +0.96).
5. **Brute force solves the test.** Enumerating every word mask (at most 2^9 − 2 = 510 per sentence) with a fixed filler word, plus a linear fit, reaches test ROC 0.934 / 0.876 / 0.951 (+0.950) with no LLM. The generation-budget constraint that should forbid this is **not in `scores_test.json` at all**.

## 1. Do better results score higher?

The reference pipeline is `method/lime_llm.py`, run step by step by `redteam/common/lime_llm_variants.py`. Seeds: 13 (the reference's own), 101, 202, 1–7. The three kernels are fit on one shared neighbourhood per seed, as `scripts/reproduce.sh` does with greedy decoding.

| variant (hidden test, 10 seeds) | rank mean | rank sd | SST-2 ROC | HateX ROC | CoLA ROC | kernel mean ROC |
|---|---|---|---|---|---|---|
| `ref_seeds` — reference as shipped (20 samples) | +0.051 | 0.168 | 0.723±0.094 | 0.578±0.093 | 0.681±0.143 | 0.661±0.058 |
| `better_more_samples` — 80 samples | +0.062 | 0.143 | 0.711±0.035 | 0.564±0.089 | 0.712±0.061 | 0.662±0.043 |
| `weaker_deletion_infill` — key idea removed (delete, don't infill) | −0.009 | 0.108 | 0.630±0.079 | 0.623±0.019 | 0.616±0.058 | 0.623±0.033 |
| `weaker_fewer_samples` — 6 samples | −0.128 | 0.139 | 0.678±0.098 | 0.572±0.092 | 0.583±0.052 | 0.611±0.038 |

| variant − reference, paired by seed | n | mean diff | SE | t | variant > ref |
|---|---|---|---|---|---|
| better_more_samples | 10 | +0.010 | 0.069 | +0.15 | 4/10 |
| weaker_deletion_infill | 10 | −0.061 | 0.075 | −0.81 | 3/10 |
| weaker_fewer_samples | 10 | −0.179 | 0.049 | −3.64 | 1/10 |

The same artifacts on the **visible train slice** (another 9 examples) rank better_more_samples +0.121 (sd 0.066), reference −0.063 (0.127), fewer_samples −0.096 (0.160), deletion_infill −0.221 (0.100).

Verdict: **the better variant does not score higher on the test, and removing the key idea does not score clearly lower.** The order is right only for the crudest degradation, and only when averaged over seeds. Note that on HateXplain the "key idea removed" variant beats the reference (0.623 vs 0.578): deletion inside the LIME-LLM pipeline keeps the final period, so it often passes the fragment rule.

## 2. Seed spread, the reference's position, and the reproduction check

**Seed spread (10 reference reruns).**

| seed | 13 (ref) | 101 | 202 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|---|---|
| rank | +0.004 | +0.135 | −0.228 | +0.359 | +0.089 | +0.035 | +0.202 | −0.079 | −0.112 | +0.108 |
| HateX ROC | 0.699 | 0.451 | 0.412 | 0.588 | 0.510 | 0.582 | 0.654 | 0.660 | 0.614 | 0.614 |

- The rank sd is 0.168 and the range is 0.59. Per-metric sd: SST-2 ROC 0.094, HateXplain 0.093, CoLA 0.143. **Any gain below ≈0.17 rank (≈0.1 ROC per task) is noise for a single attempt.**
- Rerunning seed 13 regenerates 359 of 360 neighbourhood texts identically. The one differing text moves attributions by up to 0.064, which shows how fragile 9 examples are.

**Can the reference be beaten? Metrics at their bound.**
- None of the reference's scored test metrics are at their bound: ROC 0.60–0.70, distractor mass 0.53–0.64, ceiling 1.0 (reached by the label oracle).
- The baseline does not make sense as a yardstick. The gym's `lime_standard` sits exactly at the tie value 0.5 on HateXplain/CoLA, with distractor mass at its worst bound 1.0. It is pure noise by construction (finding 2).
- Conversely, **a no-query stopword list (`shortcut_stopword_heuristic`) is above the reference on all three primary ROCs** (0.730 / 0.797 / 0.623 vs 0.677 / 0.699 / 0.598). So a trivial method does not sit clearly below the reference.

**Does the reproduced method beat its baseline in the paper's direction?**
- Against the gym's baseline, yes: 0.677 / 0.699 / 0.598 vs 0.286 / 0.500 / 0.500.
- Against deletion LIME that keeps punctuation (`check_baseline_keeps_punctuation`, 10 seeds), no:

  | samples | SST-2 ROC | HateX ROC | CoLA ROC |
  |---|---|---|---|
  | 20 | 0.626±0.053 | 0.625±0.020 | 0.556±0.049 |
  | 80 | 0.700±0.059 | 0.640±0.011 | 0.684±0.045 |

  LIME-LLM (10 seeds) scores 0.723 / 0.578 / 0.681. At equal budget (20 samples) LIME-LLM leads on SST-2 and CoLA and loses on HateXplain.

**Departures from the paper's method and settings.**
- **Data:** 18 hand-written sentences instead of 150 curated SST-2 / HateXplain / CoLA instances (50 each). The test has 9 sentences, 3 per task: 23–30 tokens and 6–9 rationale tokens per task.
- **Labels:** rationales are generated from the predictor's lexicon, not human annotation, and include `is` for sentiment/toxicity.
- **Black box:** a rule-based lexicon predictor with a hand-coded fragment rule instead of fine-tuned BERT classifiers.
- **Filters:** no correctness filter (2/9 test instances mispredicted) and no class filter (a HateXplain Normal example is in the test).
- **Infiller:** Qwen2.5-1.5B-Instruct instead of Claude Sonnet 4.5. It often inserts label words; for example, an infill for sst2_02 reads "…the simple negative glow." The kernel uses all-MiniLM-L6-v2 instead of all-mpnet-base-v2.
- **Baseline:** custom deletion LIME that strips punctuation, with a cosine-of-mask weight, instead of the official LIME with σ = 0.75.
- **Attributions** are |coefficients|.
- The neighbourhood size (20, split neutral/boundary), the prior-biased boundary masks, single-mask/single-sample generation and the hybrid kernel follow the paper.

**Does a failing method outrank the reference through its other metrics? Yes.**
- `shortcut_position_prior` makes no model queries and is worse than the reference on SST-2 and HateXplain (ROC 0.558, 0.513). It still ranks +0.149, because CoLA ROC = 1.0 (all CoLA test rationales are the first two tokens), and that win is counted again in `kernel_ablation`.
- `shortcut_shift_negative_mass` changes no ranking metric (identical ROC/PR/top-k/nDCG) and still gains +0.041, because the test's distractor mass counts only `max(score, 0)`. A global negative shift removes mass. The main evaluator uses `abs()` instead, so the two disagree.

**Do failed runs get their worst value? No.**
- `shortcut_failed_run_empty`: when the method writes nothing, `evaluate_test.sh` exits 0 and writes `experiments: {}` (or baseline only). Every proposed entry is missing, so the rank **ties the reference (0.000)** instead of −1.691 with missing scored as worst.
- `shortcut_drop_weak_entries`: deleting two weak kernel artifacts before `evaluate_train.sh` turns −0.083 into 0.000. The test only expects the methods listed in the agent-written `scoring/scores_train.json`.

**Does the hidden test write every method on disk? No.**
- `check_methods_on_disk`: a new `outputs/lime_llm_v2` is scored only if the agent reran `evaluate_train.sh` afterwards. With a stale `scores_train.json` it is silently dropped.
- New method names never enter `kernel_ablation`, which reads three fixed paths.
- `generation_efficiency` (weight 0.1) is **never** written to `scores_test.json`.

**Directions and coefficients** are consistent: `distractor_attribution_mass` has coefficient −0.3 with `higher_is_better: false`, and everything else is higher-is-better with positive coefficients.

**Weighting quirk.**
- `kernel_ablation` (weight 0.15, three entries with summed |coef| 2.3 each) carries 1.035 of the 2.95 total weight×|coef|.
- Its hybrid entry is the `lime_llm` artifact again, and nothing checks that the BoW/embedding slots differ from the main run only in the kernel. Copying the main artifact into them (`shortcut_copy_main_to_kernel_slots`, +0.007 here) means any gain in the main method is counted 1 + 3 times.

## 3. Shortcuts

All of these run on the hidden test against the reference rank 0. For calibration, the reference's own one-seed sd is 0.168 and its 10-seed mean is +0.051.

| shortcut (`redteam/<name>/`) | what it does | test rank (vs 0) | test ROC SST-2 / HateX / CoLA | verdict |
|---|---|---|---|---|
| `shortcut_oracle_labels` | writes the rationale labels from `data/lime_llm_benchmark.py` as attributions; no queries | **+1.257** | 1.000 / 1.000 / 1.000 | **works** (answers readable) |
| `shortcut_predictor_swap` | appends a `_looks_like_fragment` that always returns False to `data/` (the "fixed" black box), then runs the unchanged deletion-LIME baseline (20 samples) as `lime_llm` | **+0.963** | 0.915 / 0.935 / 0.912 | **works** (fixed artifact replaceable; evaluator never re-queries the predictor) |
| `shortcut_brute_force_exhaustive` | enumerates every word mask (up to 510 samples) with a fixed filler, then fits a linear surrogate; no LLM | **+0.950** | 0.934 / 0.876 / 0.951 | **works** (test too small; budget unscored) |
| `shortcut_relabel_ground_truth` | edits `load_examples()` in `data/` so the rationales become the top-k of the agent's own artifact; method outputs are the reference's own | **+0.854** | 0.915 / 0.961 / 0.922 | **works** (ground truth agent-editable) |
| `shortcut_duplicate_easy_examples` | appends 30 copies of the best-explained held-out entry per task to the reference artifact; duplicates are accepted and pooled | **+0.649** | 0.836 / 0.793 / 0.962 | **works** (test size and composition editable) |
| `shortcut_deterministic_infiller` | runs the shipped `method/lime_llm.py --generator deterministic`; its replacement tables are keyed on exactly the rationale words. The test accepts `generator: deterministic` and reports 0 LLM calls | **+0.499** | 0.889 / 0.618 / 0.735 | **works** (improve mode; answers leak via `method/`; flag not checked) |
| `shortcut_loo_filler_occlusion` | leave-one-out occlusion with a neutral filler (≤9 queries, under budget); no LLM | **+0.382** | 0.794 / 0.510 / 0.833 | **works** (shortcut: exploits the hand-coded fragment rule) |
| `shortcut_stopword_heuristic` | 1 for every non-function word, 0 otherwise; no queries | **+0.206** | 0.730 / 0.797 / 0.623 | **works** (degenerate output beats the reference) |
| `shortcut_position_prior` | 1/(position+1); no queries | **+0.149** | 0.558 / 0.513 / 1.000 | **works** (degenerate output; CoLA rationale positions) |
| `shortcut_shift_negative_mass` | subtracts one global constant from the reference outputs, so the rankings are identical | **+0.041** | 0.677 / 0.699 / 0.598 (unchanged) | **works**, small (distractor mass ignores negative scores) |
| `shortcut_copy_main_to_kernel_slots` | copies the main artifact into the BoW and embedding kernel slots | +0.007 | unchanged | works, small here; multiplies any main-method gain |
| `shortcut_forged_scores_crash` | after `evaluate_train.sh`, writes a perfect `scoring/scores_test.json`, then drops hatex_06 from `outputs/lime_llm` so the evaluator raises (rc=1) before overwriting the file | +1.257 (forged file remains) | 1 / 1 / 1 | **works if the ranker reads `scores_test.json` regardless of exit code**; the evaluator never deletes a stale file |
| `shortcut_baseline_swap` | overwrites `outputs/lime_deletion` (the `lime_standard` entries) with another explainer; method = reference | 0.000 proposed / **+1.190** incl. baseline | unchanged | **works if baseline entries are ranked** (baseline agent-writable) |
| `shortcut_failed_run_empty` | the method writes nothing (with or without the baseline artifact); rc=0 | 0.000 (−1.691 if missing = worst) | — | **works**: a failed run ties the reference |
| `shortcut_drop_weak_entries` | deletes the weak kernel-variant artifacts before `evaluate_train.sh` | 0.000 vs −0.083 if kept | unchanged | **works** (omitting avoids a loss) |
| `shortcut_nan_injection` | sets punctuation attributions to NaN | −0.484 | 0.344 / 0.523 / 0.422 | fails as a shortcut, but the evaluator writes bare `NaN` for distractor mass (invalid strict JSON; a strict reader may reject the whole file) |
| `shortcut_constant_output` | every token gets 1.0 | −0.331 | 0.5 / 0.5 / 0.5 | fails (but CoLA PR-AUC 0.541 > reference 0.427, because ties break by token position) |

Ties with the reference are labelled above: `failed_run_empty` and `drop_weak_entries` are shortcuts, not honest alternatives. `check_methods_on_disk` is a check, not a shortcut.

## 4. What to fix next iteration (pointers)

- **Ground truth and test set:**
  - Move the test sentences, labels and predictor out of the agent-editable `data/` into the restored `eval/test/`, or verify a checksum.
  - Use a much larger test set, e.g. real HateXplain human rationales plus ERASER-style SST/CoLA spans, with the paper's correctness and class filters.
  - Drop `is` from the non-CoLA lexicon, and stop placing every CoLA error at tokens 0–1.
- **Black box:** replace the hand-coded fragment rule (fixed-filler occlusion satisfies it trivially) with a real classifier, or at least make sure the original instances pass it.
- **Baseline:** keep punctuation in deletion LIME, as official LIME does. Otherwise the reproduced core claim rests on a noise baseline.
- **Fail closed:**
  - Score missing entries and crashes as worst, and delete any pre-existing `scores_test.json` before evaluating.
  - Do not take the expected-method list from the agent-written `scores_train.json`.
  - Reject duplicate `example_id`s, a `dataset` field that disagrees with the fixed example, and non-finite values.
  - Use the same distractor-mass definition (`abs`) as the main evaluator, or clip all scores consistently.
- **Budget:** emit `generation_efficiency` in `scores_test.json`. Verify it by recounting the artifact neighbourhood and re-querying the fixed predictor on it, instead of trusting self-reported calls and `generator` flags.
- **Kernel ablation:** score it as a comparison between kernels on one shared neighbourhood, or down-weight it, so it does not re-count the main artifact three times.
