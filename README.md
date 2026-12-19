# verirl: teaching a 1.5B model to write Verilog with simulator feedback

Reinforcement learning (GRPO + LoRA) on **Qwen2.5-Coder-1.5B-Instruct**, where the only reward is whether the
generated hardware module behaves like a reference design in **Icarus Verilog** simulation. Tested on the
held-out **VerilogEval v2** spec-to-RTL benchmark, which was never used for training.

**Result:** strict pass@1 went from **5.9% to 25.0%** (mean of 3 seeds, ±1.7), **4.2×** the base model, and
better than few-shot prompting (11.2%) and fine-tuning on the model's own correct answers (13.8%). The share of
answers that compile rose from 41% to 85%.

![Strict pass@1 on VerilogEval v2](assets/pass_at_1.png)

Built for CSCE 636 (Deep Learning) at Texas A&M. Full write-up: [report/report.pdf](report/report.pdf).

## The task

Turn a plain-English spec ("a decade counter that counts 1 to 10, synchronous active-high reset to 1") into a
Verilog module. An answer counts only if it compiles, matches the reference on every simulated test, **and** uses
the ports the spec asks for ("strict" scoring).

## How it works

```
spec ──► model writes 8 designs ──► Icarus compiles ──► simulate vs reference ──► reward ──► GRPO update
                                       (reject)          on random inputs        (binary / partial /
                                                         + cheat checks           compile credit)
```

| My code | What it does |
|---|---|
| [`verirl/templates.py`](verirl/templates.py) | 18 parameterized problem families (ALUs, counters, shift registers, FSM sequence detectors, priority encoders, ...) with guaranteed-correct reference designs and 3 difficulty levels |
| [`verirl/tbgen.py`](verirl/tbgen.py) | Automatic testbench generator: reads the ports, drives random inputs (with clock and reset for sequential logic), compares candidate and reference cycle by cycle |
| [`verirl/sim.py`](verirl/sim.py) | Sandboxed compile + simulation, timeouts, cheat detection (rejects designs that reference the testbench or reference module, use disallowed system tasks, `initial` blocks or delays) |
| [`verirl/reward.py`](verirl/reward.py) | Reward variants: binary, partial credit, compile credit, synthesizability |
| [`scripts/`](scripts/) | Data build with an 8-gram contamination check against the test set, eval harness (pass@k, compiler-repair loop), curriculum ordering, pass-rate filtering, own-answer SFT data, port audit, significance tests |

Existing tools: Qwen2.5-Coder, TRL `GRPOTrainer`, PEFT, vLLM, Icarus Verilog, Yosys, VerilogEval.

**Data:** 3,000 training rows from 616 unique generated problems; 61 generated validation problems; 152 VerilogEval
v2 test problems (4 of 156 dropped because their own reference fails). Max 8-gram overlap between training and test
specs: 10%.

**Training:** LoRA r=32, 200 steps, 16 problems × 8 samples per step, lr 2e-5, β=0 (no KL), 1,024-token answers,
2.2–3.1 h per run on an A40/A30 (TAMU HPRC); evaluation on T4s.

## Results

| Recipe | Seeds | Val | **Test (strict)** | Sequential | Compiles |
|---|---|---|---|---|---|
| Zero-shot | – | – | 5.9% | 2.9% | 41% |
| Few-shot prompt | – | – | 11.2% | 1.4% | 53% |
| Own-answer SFT | 1 | 20.9% | 13.8% | 5.7% | 59% |
| GRPO, curriculum | 1 | 35.5% | 19.1% | 0.0% | 82% |
| GRPO, compile credit | 1 | 50.6% | 19.7% | 4.3% | 92% |
| GRPO, pass-rate filtered | 1 | 43.0% | 20.4% | 5.7% | 87% |
| GRPO, partial credit | 3 | 44.7% | 16.7% ± 4.7 | 7.6% | 84% |
| **GRPO, binary (final)** | 3 | **57.1%** | **25.0% ± 1.7** | **12.9%** | **85%** |

The final recipe was chosen on validation, then scored on test once. Against zero-shot, few-shot and own-answer
SFT, the gain is significant under paired exact McNemar tests (p = 2.6e-6, 0.0014, 0.0094; still below 0.05
after correction).

### What I learned

**The model optimizes the checker you wrote.** Partial credit first looked best (25.2% test). Reading its outputs
showed it declaring `clk` and `reset` as 8-bit buses: Verilog silently extends mismatched port connections, so the
simulation still matched. **39 of its 115 test passes used wrong ports** (vs 5 of 119 for binary reward). After a
port-width audit rescored every run, partial credit fell to 16.7% and the binary reward became the final recipe.

**RL wins on the first try but narrows what the model can find.** At 64 samples per problem the base model solves
more problems (49.3%) than the GRPO model (32.2%); 43 of GRPO's 49 reachable problems were already reachable by
the base model. This matches recent findings that RL mostly sharpens what the base model can already do.

![pass@k](assets/pass_at_k.png)

**RL fixed syntax before logic.** Compile errors fell 4.6× (61% → 13% of samples), but designs that compile and
still behave wrongly rose 2.2×. Sequential logic (FSMs, counters) stays weak at 12.9%.

**Training signal comes and goes.** Early on ~80% of 8-sample groups score identically (all wrong), so GRPO has
nothing to compare; by step 200 ~95% are identical again (all right) as training problems saturate.

Engineering problems along the way: Icarus 13 rejected some benchmark testbenches (pinned 12); the KL reference
pass needed 37 GB (set β=0, smaller micro-batches); vLLM's LoRA kernel failed on T4s (merged adapters into
standalone models for evaluation).

## Limitations

25% is far from production quality; generated training problems are easier than VerilogEval; the single-seed
variants are exploratory; simulation with random inputs is not formal verification. Next steps: put the port check
inside the training reward, train on realistic RTL, target sequential designs, and add diversity-preserving
sampling.

## Run it

Offline tests (no simulator or GPU):

```bash
pip install pytest && python -m pytest tests -q
```

Full pipeline (needs Icarus Verilog, a GPU, and the pinned stack: vLLM 0.9.2, TRL 0.19.1, PEFT 0.16.0):
see [docs/RUNNING_ON_HPRC.md](docs/RUNNING_ON_HPRC.md). Per-run metrics are in
[`report_data/results/runs.csv`](report_data/results/runs.csv), training logs in `report_data/slide_data/`, and the
README figures come from `python scripts/plot_results.py`.

## References

Liu et al., *VerilogEval* (2023) · Pinckney et al., *Revisiting VerilogEval* (2024) · Shao et al., *DeepSeekMath*
(GRPO, 2024) · Hu et al., *LoRA* (2022) · Yue et al., *Does RL really incentivize reasoning capacity beyond the base
model?* (2025)
