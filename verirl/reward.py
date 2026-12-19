"""Reward functions for GRPO (own work).

Variants (experiment E1):
  binary          1 if the design passes simulation, else 0
  compile_credit  binary, plus 0.1 if it at least compiles
  partial         fraction of test samples matched (0 if it does not compile)
  binary_synth    binary, but also requires Yosys synthesis to succeed
All variants run in strict mode (cheats score 0).
"""
import os
from concurrent.futures import ThreadPoolExecutor

from .extract import extract_code, format_ok
from .sim import run_sim, synth_ok

VARIANTS = ("binary", "compile_credit", "partial", "binary_synth")


def score_one(text, ref_sv, test_sv, variant="binary"):
    code = extract_code(text)
    r = run_sim(code, ref_sv, test_sv, strict=True)
    st = r["status"]
    if variant == "binary":
        return 1.0 if st == "pass" else 0.0
    if variant == "compile_credit":
        if st == "pass":
            return 1.0
        return 0.1 if st in ("fail", "timeout", "runtime_error") else 0.0
    if variant == "partial":
        if st in ("pass", "fail") and r["samples"]:
            return 1.0 - r["mismatches"] / r["samples"]
        return 0.0
    if variant == "binary_synth":
        return 1.0 if (st == "pass" and synth_ok(code)) else 0.0
    raise ValueError(variant)


def _text(c):
    # TRL passes conversational completions as [{"role": "assistant", "content": ...}]
    return c[0]["content"] if isinstance(c, list) else c


def make_reward_funcs(variant="binary", format_weight=0.0, think=True, workers=None):
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", min(32, os.cpu_count() or 8)))
    pool = ThreadPoolExecutor(max_workers=workers)

    def correctness(prompts, completions, ref_sv, test_sv, **kw):
        texts = [_text(c) for c in completions]
        return list(pool.map(lambda a: score_one(a[0], a[1], a[2], variant), zip(texts, ref_sv, test_sv)))

    correctness.__name__ = f"correct_{variant}"
    funcs = [correctness]
    if format_weight > 0:
        def fmt(prompts, completions, **kw):
            return [format_weight if format_ok(_text(c), think) else 0.0 for c in completions]
        fmt.__name__ = "format"
        funcs.append(fmt)
    return funcs
