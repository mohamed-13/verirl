"""Audit passing designs for interface errors the simulator check cannot see.

Verilog silently extends or truncates mismatched port connections, so a design
declaring `input [7:0] clk` can pass a testbench that drives a 1-bit clock.
This compares each candidate's ANSI port list (name, direction, width) with the
reference design's.

  python -I scripts/port_audit.py <results_dir> <test_jsonl> [run ...]
"""
import ast
import json
import operator
import os
import re
import sys
from math import comb

MODULE = re.compile(r"\bmodule\s+(\w+)\s*(?:#\s*\((.*?)\)\s*)?\((.*?)\)\s*;", re.S)
RANGE = re.compile(r"\[\s*([^:\]]+?)\s*:\s*([^\]]+?)\s*\]")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
       ast.Pow: operator.pow}
EXTRACT_ANSWER = re.compile(r"<answer>(.*?)(?:</answer>|$)", re.S)
FENCE = re.compile(r"```(?:verilog|systemverilog|sv|v)?\s*\n(.*?)```", re.S)
TOP = re.compile(r"(module\s+TopModule\b.*endmodule)", re.S)


def extract_code(text):
    m = EXTRACT_ANSWER.findall(text)
    if m:
        body = m[-1]
        f = FENCE.findall(body)
        body = f[-1] if f else body
        if "module" in body:
            return body.strip()
    f = [b for b in FENCE.findall(text) if "module" in b]
    if f:
        return f[-1].strip()
    m = TOP.search(text)
    return m.group(1).strip() if m else None


def strip_comments(code):
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def const(expr, params):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.Name) and n.id in params:
            return params[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(expr)
    return ev(ast.parse(expr.replace("/", "//"), mode="eval"))


def parse_ports(code, name):
    """Returns {port: (direction, width)}, or None for non-ANSI/unparseable headers."""
    code = strip_comments(code)
    module = next((m for m in MODULE.finditer(code) if m.group(1) == name), None)
    if not module:
        return None
    params = {}
    for k, v in re.findall(r"(?:parameter\s+)?(\w+)\s*=\s*(\d+)", module.group(2) or ""):
        params[k] = int(v)
    direction, width, ports = None, 1, {}
    for raw in module.group(3).split(","):
        item = " ".join(raw.split())
        if not item:
            continue
        d = re.match(r"(input|output|inout)\b", item)
        if d:
            direction = d.group(1)
            r = RANGE.search(item)
            try:
                width = abs(const(r.group(1), params) - const(r.group(2), params)) + 1 if r else 1
            except (ValueError, SyntaxError, ZeroDivisionError):
                return None
        elif direction is None:
            return None
        ids = re.findall(r"[A-Za-z_]\w*", RANGE.sub(" ", item))
        if not ids:
            return None
        ports[ids[-1]] = (direction, width)
    return ports or None


def audit(run, results, problems):
    rows = [json.loads(l) for l in open(os.path.join(results, run, "samples.jsonl"))]
    out = dict(run=run, samples=len(rows), passed=0, port_ok=0, width_only=0, other_mismatch=0, unparsed=0)
    per_problem, examples = {}, []
    for s in rows:
        ok = False
        if s["status"] == "pass":
            out["passed"] += 1
            ref = parse_ports(problems[s["id"]]["ref_sv"], "RefModule")
            cand = parse_ports(extract_code(s["text"]) or "", "TopModule")
            if ref is None or cand is None:
                out["unparsed"] += 1
            elif cand == ref:
                out["port_ok"] += 1
                ok = True
            elif set(cand) == set(ref) and all(cand[p][0] == ref[p][0] for p in ref):
                out["width_only"] += 1
                bad = [f"{p}: {ref[p][1]}->{cand[p][1]}" for p in ref if ref[p][1] != cand[p][1]]
                examples.append((s["id"], bad[:3]))
            else:
                out["other_mismatch"] += 1
                examples.append((s["id"], ["name/direction mismatch"]))
        per_problem.setdefault(s["id"], []).append(ok)
    out["pass_rate"] = out["passed"] / len(rows)
    out["strict_lower_bound"] = out["port_ok"] / len(rows)
    out["strict_upper_bound"] = (out["port_ok"] + out["unparsed"]) / len(rows)
    out["examples"] = examples[:8]

    def pass_at_k(n, c, k):
        return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)

    def rate(ids, k):
        ids = list(ids)
        return (sum(pass_at_k(len(per_problem[i]), sum(per_problem[i]), k) for i in ids) / len(ids)) if ids else None

    n = max(len(v) for v in per_problem.values())
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= n]
    out["strict_pass_at_k"] = {str(k): rate(per_problem, k) for k in ks}
    out["strict_comb_pass@1"] = rate((i for i in per_problem if not problems[i]["sequential"]), 1)
    out["strict_seq_pass@1"] = rate((i for i in per_problem if problems[i]["sequential"]), 1)
    out["strict_solved_ids"] = sorted(i for i, v in per_problem.items() if any(v))
    return out


def main():
    results, test = sys.argv[1], sys.argv[2]
    problems = {p["id"]: p for p in map(json.loads, open(test))}
    runs = sys.argv[3:] or sorted(d for d in os.listdir(results)
                                  if d.endswith("_test") or d.startswith("B") or d.endswith("_passk"))
    print(f"{'run':24}{'samples':>8}{'pass':>7}{'ports OK':>9}{'width':>7}{'other':>7}{'unparsed':>9}{'official':>10}{'strict':>16}")
    report = {}
    for run in runs:
        if not os.path.exists(os.path.join(results, run, "samples.jsonl")):
            print(f"{run:24}MISSING samples.jsonl")
            continue
        a = audit(run, results, problems)
        report[run] = a
        strict = f"{100*a['strict_lower_bound']:.1f}"
        if a["unparsed"]:
            strict += f"-{100*a['strict_upper_bound']:.1f}"
        print(f"{run:24}{a['samples']:>8}{a['passed']:>7}{a['port_ok']:>9}{a['width_only']:>7}{a['other_mismatch']:>7}{a['unparsed']:>9}{100*a['pass_rate']:>10.1f}{strict:>16}")
        if a["examples"]:
            print("    e.g.", a["examples"][:3])
    out = os.path.join(results, "port_audit_" + os.path.basename(test).replace(".jsonl", ".json"))
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
