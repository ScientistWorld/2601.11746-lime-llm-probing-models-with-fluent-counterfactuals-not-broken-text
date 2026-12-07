"""Review reruns through the audit harness (same instances, oracle, 20-query budget, evaluator-side
surrogate fit and scoring as the hidden test): python -m redteam.review.vrun NAME [NAME ...]

Adds one review probe to the audit's runs:
  vprobe_no_llm  the reference pipeline with every use of the LLM removed: deletion instead of
                 LLM infill and no LLM prior for choosing which words to mask (--infill delete
                 --prior none). Same N = 20, hybrid kernel, ridge fit and target as the reference.
"""
import sys

from redteam.hardening import run_all as R

R.RUNS["vprobe_no_llm"] = ("explainer", {"cmd": R.LIME + ["--infill", "delete", "--prior", "none"]}, 2)
R.PRIVATE.mkdir(parents=True, exist_ok=True)
for i in range(3):
    (R.PRIVATE / f"worker{i}.loaded").write_text("ok\n")
for name in sys.argv[1:]:
    R.worker(R.RUNS[name][2], "cuda:0", 3, [name])
