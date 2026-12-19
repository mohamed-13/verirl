"""Recompute every number used in the slides from the raw result files.

  python -I scripts/report_numbers.py report_data report/numbers.json
"""
import collections
import csv
import json
import math
import os
import statistics as st
import sys

root, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(os.path.join(root, "results/runs.csv"))))
counts = collections.Counter(r["run_name"] for r in rows)
R = {r["run_name"]: r for r in rows}


def summary(run):
    return json.load(open(os.path.join(root, "results", run, "summary.json")))


def samples(run):
    return [json.loads(l) for l in open(os.path.join(root, "results", run, "samples.jsonl"))]


def mean_sd(names, key):
    x = [100 * summary(n)[key] for n in names]
    return {"mean": st.mean(x), "sd": st.stdev(x), "seeds": x}


def mcnemar(a, b):
    A = {x["id"]: x["status"] == "pass" for x in samples(a)}
    B = {x["id"]: x["status"] == "pass" for x in samples(b)}
    assert set(A) == set(B)
    oa = sum(A[i] and not B[i] for i in A)
    ob = sum(B[i] and not A[i] for i in A)
    n = oa + ob
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(oa, ob) + 1)) / 2 ** n) if n else 1
    return {"only_first": oa, "only_second": ob, "p": p}


single = {}
for name in ["B0_zeroshot", "B0_nothink", "B1_fewshot", "B3_repair", "B5_rft_test", "R0_test", "E1_partial_test",
             "E1_compile_test", "E2_curriculum_test", "E3_filtered_test"]:
    s = summary(name)
    single[name] = {k: s.get(k) for k in ("n_problems", "n", "temperature", "think", "fewshot", "repair_rounds", "model",
                                          "pass@1", "comb_pass@1", "seq_pass@1", "compile_rate", "cheat_flag_rate",
                                          "truncated_rate", "mean_tokens", "status_counts")}
    single[name]["solved"] = round(s["pass@1"] * s["n_problems"])

val = {n: summary(n)["pass@1"] for n in ["base_val", "B5_rft_val", "R0_val", "E1_partial_val", "E1_compile_val",
                                          "E2_curriculum_val", "E3_filtered_val"]}
multi = {}
for recipe in ["R0", "E1_partial"]:
    seeds = [recipe, f"{recipe}_s1", f"{recipe}_s2"]
    tests = [s + "_test" for s in seeds]
    multi[recipe] = {
        "val": mean_sd([s + "_val" for s in seeds], "pass@1"),
        **{k: mean_sd(tests, k) for k in ("pass@1", "comb_pass@1", "seq_pass@1", "compile_rate")},
    }

ks = [1, 2, 4, 8, 16, 32, 64]
passk = {n: [100 * summary(r)[f"pass@{k}"] for k in ks]
         for n, r in [("Base", "B2_passk"), ("R0", "R0_passk"), ("E1_partial", "E1_partial_passk")]}
status = {r: summary(r)["status_counts"] for r in ("B2_passk", "E1_partial_passk", "R0_passk")}

curves = {}
for run in ["R0", "R0_s1", "R0_s2", "E1_partial", "E1_partial_s1", "E1_partial_s2", "E1_compile", "E2_curriculum", "E3_filtered"]:
    L = [json.loads(l) for l in open(os.path.join(root, "slide_data/train_logs", run + ".jsonl"))]
    L = [x for x in L if "reward" in x]
    curves[run] = dict(step=[x["step"] for x in L], reward=[x["reward"] for x in L],
                       zero=[x["frac_reward_zero_std"] for x in L], length=[x["completions/mean_length"] for x in L],
                       correct=[x.get("rewards/correct_binary/mean") for x in L])

result = dict(
    duplicate_run_names={k: v for k, v in counts.items() if v > 1},
    single=single, val=val, multi=multi, ks=ks, passk=passk, status=status,
    # B1/B5 per-sample files were not exported; those two tests were computed on HPRC
    # with the same function and are recorded here from that output.
    mcnemar={**{b: mcnemar("E1_partial_test", b) for b in ("B0_zeroshot", "R0_test")},
             "B1_fewshot": {"only_first": 25, "only_second": 7, "p": 0.002102, "source": "HPRC output"},
             "B5_rft_test": {"only_first": 24, "only_second": 8, "p": 0.007, "source": "HPRC output"}},
    data=json.load(open(os.path.join(root, "data/data_report.json"))),
    curves_summary={k: dict(n=len(v["step"]), first20=st.mean(v["reward"][:20]), last20=st.mean(v["reward"][-20:]),
                            zero_first20=st.mean(v["zero"][:20]), zero_last20=st.mean(v["zero"][-20:]))
                    for k, v in curves.items()},
)
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(result, open(out, "w"), indent=1)
json.dump(curves, open(os.path.join(os.path.dirname(out), "curves.json"), "w"))

print("duplicates:", result["duplicate_run_names"])
for k, v in single.items():
    print(f"{k:20} solved={v['solved']:>3}/{v['n_problems']} pass={100*v['pass@1']:.1f} comb={100*v['comb_pass@1']:.1f} seq={100*v['seq_pass@1']:.1f} "
          f"compile={100*v['compile_rate']:.1f} cheat={100*v['cheat_flag_rate']:.1f} trunc={100*v['truncated_rate']:.1f} toks={v['mean_tokens']:.0f} n={v['n']} T={v['temperature']}")
print("val", {k: round(100 * v, 1) for k, v in val.items()})
for k, v in multi.items():
    print(k, {m: (round(x["mean"], 1), round(x["sd"], 1)) for m, x in v.items()}, [round(s, 1) for s in v["pass@1"]["seeds"]])
print("passk", {k: [round(x, 1) for x in v] for k, v in passk.items()})
print("status", status)
print("mcnemar", result["mcnemar"])
print("curves", {k: {a: round(b, 3) for a, b in v.items()} for k, v in result["curves_summary"].items()})
print("data", {k: v for k, v in result["data"].items() if not isinstance(v, dict)})
