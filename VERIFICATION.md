# Verification Report (iteration 11, hardening)

- **`validate.py`:** `python3 validate.py` and `python3 validate.py --post-design` pass.
  - The only warnings are about the evaluator-owned LIME baseline (`eval/*/lime_baseline.py`), which computes the baseline itself by design.
- **Reference runs:**
  - The hidden-test reference was produced by `scripts/evaluate_test.sh` running alone (job `c0bbaed1-47e`, H200, 35 min).
  - The train reference was produced by `scripts/evaluate_train.sh` running alone (job `b1b604ec-045`), with the same method and evaluator code.
- **Fresh clone:**
  - `scripts/download.sh` fetches every model from pinned Hugging Face revisions and the raw datasets via `eval/test/fetch_raw.sh`.
  - Committed code does not reference `shared/`.
  - The container builds from `environment/`.
- **Milestone:** `core_claim_plus`. LIME-LLM beats budget-matched LIME on all three tasks in the paper's direction, and a stronger backbone scores higher. The paper's kernel-ablation ordering does not reproduce, and the margin over LIME is much smaller than the paper's (see `HARDENING.md` §7).
