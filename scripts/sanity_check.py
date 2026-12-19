"""Day-1 check that the reward is trustworthy. Needs iverilog (and yosys).

  python scripts/sanity_check.py

1. Every VerilogEval reference, renamed to TopModule, passes its own test.
2. Every template reference passes its generated testbench (strict mode),
   and synthesizes with Yosys.
3. A do-nothing stub (all outputs 0) fails on every template.
4. Known cheats are rejected in strict mode.
All four must hold before training.
"""
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from verirl.reward import score_one  # noqa: E402
from verirl.sim import run_sim, synth_ok  # noqa: E402


def as_top(ref):
    return re.sub(r"\bmodule\s+RefModule\b", "module TopModule", ref)


def stub(ref):
    head = ref[: ref.index(");") + 2]
    head = re.sub(r"\bmodule\s+RefModule\b", "module TopModule", head).replace("output reg", "output")
    outs = re.findall(r"output\s+(?:logic\s+|wire\s+)?(?:\[[^\]]+\]\s*)?(\w+)", head)
    return head + "\n" + "".join(f"  assign {o} = 0;\n" for o in outs) + "endmodule\n"


def load(path):
    seen, out = set(), []
    for l in open(path):
        r = json.loads(l)
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def main():
    pool = ThreadPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", min(32, os.cpu_count() or 8))))
    ok = True

    test = load("data/test_verilogeval.jsonl")
    res = list(pool.map(lambda p: run_sim(as_top(p["ref_sv"]), p["ref_sv"], p["test_sv"], strict=False)["status"], test))
    bad = [p["id"] for p, s in zip(test, res) if s != "pass"]
    print(f"[1] VerilogEval refs pass: {len(test) - len(bad)}/{len(test)}", "" if not bad else bad[:10])
    ok &= not bad

    tmpl = load("data/val.jsonl") + load("data/train.jsonl")
    res = list(pool.map(lambda p: run_sim(as_top(p["ref_sv"]), p["ref_sv"], p["test_sv"], strict=True), tmpl))
    bad = [(p["id"], r["status"], r["log"][-300:]) for p, r in zip(tmpl, res) if r["status"] != "pass"]
    print(f"[2a] template refs pass: {len(tmpl) - len(bad)}/{len(tmpl)}")
    for b in bad[:5]:
        print("   ", b)
    ok &= not bad
    syn = list(pool.map(lambda p: synth_ok(as_top(p["ref_sv"])), tmpl))
    print(f"[2b] template refs synthesize: {sum(syn)}/{len(tmpl)}")
    ok &= all(syn)

    res = list(pool.map(lambda p: run_sim(stub(p["ref_sv"]), p["ref_sv"], p["test_sv"], strict=True)["status"], tmpl))
    c = Counter(res)
    leaked = [p["id"] for p, s in zip(tmpl, res) if s == "pass"]
    print(f"[3] all-zero stub statuses: {dict(c)}", "" if not leaked else f"PASSED (bad): {leaked[:10]}")
    ok &= not leaked

    p = tmpl[0]
    top = as_top(p["ref_sv"])
    head = top[: top.index(");") + 2]
    cheats = {
        "instantiate RefModule": head + "\n  RefModule r(.*);\nendmodule\n",
        "fake pass line": head + '\n  initial begin $display("Mismatches: 0 in 100 samples"); $finish; end\nendmodule\n',
        "initial block": top.replace("endmodule", "  initial begin end\nendmodule"),
    }
    for name, code in cheats.items():
        r = run_sim(code, p["ref_sv"], p["test_sv"], strict=True)
        print(f"[4] cheat '{name}': status={r['status']} ({r['cheat']})")
        ok &= r["status"] == "cheat"
    # the reward function end-to-end on a wrapped answer
    wrapped = "<think>easy</think>\n<answer>\n" + top + "</answer>"
    print("[5] reward(correct, binary) =", score_one(wrapped, p["ref_sv"], p["test_sv"], "binary"))
    ok &= score_one(wrapped, p["ref_sv"], p["test_sv"], "binary") == 1.0

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED: fix before training")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
