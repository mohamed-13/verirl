"""Final strict numbers for the slides (a pass requires correct ports too).

  python -I scripts/final_numbers.py report_data report/final_numbers.json
"""
import json
import math
import os
import statistics as st
import sys

root, out = sys.argv[1], sys.argv[2]
T = json.load(open(os.path.join(root, "results/port_audit_test_verilogeval.json")))
V = json.load(open(os.path.join(root, "results/port_audit_val.json")))
S = lambda run: json.load(open(os.path.join(root, "results", run, "summary.json")))
N = 152


def strict(a, key="1"):
    return 100 * a["strict_pass_at_k"][key]


def seeds(recipe):
    return [recipe, f"{recipe}_s1", f"{recipe}_s2"]


def stat(xs):
    return {"mean": st.mean(xs), "sd": st.stdev(xs), "seeds": xs}


def mcnemar(a, b):
    A, B = set(T[a]["strict_solved_ids"]), set(T[b]["strict_solved_ids"])
    x, y = len(A - B), len(B - A)
    n = x + y
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1
    return {"first_only": x, "second_only": y, "p": p, "holm_family": 4}


ladder = [("Zero-shot", "B0_zeroshot"), ("Compiler repair", "B3_repair"), ("Few-shot", "B1_fewshot"),
          ("Own-answer SFT", "B5_rft_test"), ("GRPO: curriculum", "E2_curriculum_test"),
          ("GRPO: compile credit", "E1_compile_test"), ("GRPO: filtered", "E3_filtered_test")]
result = dict(
    ladder=[dict(name=n, run=r, official=100 * T[r]["pass_rate"], strict=strict(T[r]), solved=T[r]["port_ok"],
                 comb=100 * T[r]["strict_comb_pass@1"], seq=100 * T[r]["strict_seq_pass@1"],
                 compile=100 * S(r)["compile_rate"]) for n, r in ladder],
    recipes={rec: dict(
        val_strict=stat([strict(V[s + "_val"]) for s in seeds(rec)]),
        val_official=stat([100 * V[s + "_val"]["pass_rate"] for s in seeds(rec)]),
        test_strict=stat([strict(T[s + "_test"]) for s in seeds(rec)]),
        test_official=stat([100 * T[s + "_test"]["pass_rate"] for s in seeds(rec)]),
        comb=stat([100 * T[s + "_test"]["strict_comb_pass@1"] for s in seeds(rec)]),
        seq=stat([100 * T[s + "_test"]["strict_seq_pass@1"] for s in seeds(rec)]),
        compile=stat([100 * S(s + "_test")["compile_rate"] for s in seeds(rec)]),
        wrong_port_passes=sum(T[s + "_test"]["passed"] - T[s + "_test"]["port_ok"] for s in seeds(rec)),
        passes=sum(T[s + "_test"]["passed"] for s in seeds(rec)),
    ) for rec in ("R0", "E1_partial")},
    single_seed_val={r: strict(V[r + "_val"]) for r in ("E1_compile", "E2_curriculum", "E3_filtered", "B5_rft")},
    base_val=strict(V["base_val"]),
    ks=[1, 2, 4, 8, 16, 32, 64],
    passk={n: [strict(T[r], str(k)) for k in (1, 2, 4, 8, 16, 32, 64)]
           for n, r in (("Base", "B2_passk"), ("GRPO binary", "R0_passk"), ("GRPO partial", "E1_partial_passk"))},
    mcnemar_seed0={b: mcnemar("R0_test", b) for b in ("B0_zeroshot", "B1_fewshot", "B5_rft_test", "E1_partial_test")},
)
sol = {n: set(T[r]["strict_solved_ids"]) for n, r in (("base", "B2_passk"), ("r0", "R0_passk"), ("partial", "E1_partial_passk"))}
result["coverage"] = dict(base=len(sol["base"]), r0=len(sol["r0"]), both=len(sol["base"] & sol["r0"]),
                          r0_only=len(sol["r0"] - sol["base"]), base_only=len(sol["base"] - sol["r0"]),
                          r0_only_ids=sorted(sol["r0"] - sol["base"]))
outcomes = {}
for label, run in (("Base", "B2_passk"), ("GRPO binary", "R0_passk")):
    c, a = S(run)["status_counts"], T[run]
    total = sum(c.values())
    outcomes[label] = dict(valid_pass=100 * a["port_ok"] / total,
                           wrong_port_pass=100 * (a["passed"] - a["port_ok"]) / total,
                           wrong_behavior=100 * c.get("fail", 0) / total,
                           compile_error=100 * c.get("compile_error", 0) / total,
                           no_code=100 * c.get("no_code", 0) / total,
                           other=100 * (c.get("timeout", 0) + c.get("runtime_error", 0)) / total)
result["outcomes"] = outcomes
b, r = result["ladder"][0]["strict"], result["recipes"]["R0"]["test_strict"]["mean"]
result["headline"] = dict(base=b, final=r, multiple=r / b, gain=r - b)
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(result, open(out, "w"), indent=1)
print(json.dumps({k: result[k] for k in ("headline", "recipes", "single_seed_val", "base_val", "passk", "mcnemar_seed0", "coverage", "outcomes")}, indent=1)[:7000])
print([(x["name"], round(x["strict"], 1), x["solved"], round(x["compile"], 1)) for x in result["ladder"]])
