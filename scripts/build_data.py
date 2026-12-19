"""Build data/train.jsonl, data/val.jsonl (own templates) and
data/test_verilogeval.jsonl (VerilogEval v2 spec-to-RTL), plus a
contamination report comparing template specs with test specs.

  python scripts/build_data.py --verilog_eval_dir $SCRATCH/verilog-eval
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from verirl import templates  # noqa: E402


# Problems where even the official reference design fails its own testbench
# (checked with scripts/sanity_check.py, iverilog 12). Excluded for every method.
EXCLUDE = {
    "Prob099_m2014_q6c": "spec/reference use outputs Y1,Y3 but the testbench checks Y2,Y4",
    "Prob082_lfsr32": "testbench's own time limit prints TIMEOUT at the end (official scorer fails it)",
    "Prob141_count_clock": "testbench's own time limit prints TIMEOUT at the end (official scorer fails it)",
    "Prob156_review2015_fancytimer": "testbench's own time limit prints TIMEOUT at the end (official scorer fails it)",
}


def load_verilogeval(root):
    d = os.path.join(root, "dataset_spec-to-rtl")
    probs = []
    for pf in sorted(glob.glob(os.path.join(d, "*_prompt.txt"))):
        stem = pf[: -len("_prompt.txt")]
        pid = os.path.basename(stem)
        if pid in EXCLUDE:
            continue
        spec = open(pf).read()
        ref = open(stem + "_ref.sv").read()
        test = open(stem + "_test.sv").read()
        probs.append(dict(id=pid, family="verilogeval", difficulty=None,
                          sequential=bool(re.search(r"posedge|negedge", ref)),
                          spec=spec, ref_sv=ref, test_sv=test, source="verilogeval"))
    return probs


def body_text(spec):
    """Description only: drop the shared header and the port list lines."""
    s = spec.replace(templates.HEADER, "")
    return "\n".join(l for l in s.splitlines() if not l.strip().startswith("- ")).lower()


def ngrams(text, n=8):
    w = re.findall(r"[a-z0-9_]+", text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verilog_eval_dir", required=True)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    test = load_verilogeval(a.verilog_eval_dir)
    assert len(test) == 156 - len(EXCLUDE), f"expected {156 - len(EXCLUDE)} VerilogEval problems, got {len(test)}"
    train, val = templates.make_splits(a.n_train, a.n_val, seed=a.seed)
    assert not ({p["id"] for p in train} & {p["id"] for p in val}), "train/val overlap"

    # contamination check: share of each template's 8-grams that appear in any test spec
    test_grams = set()
    for p in test:
        test_grams |= ngrams(body_text(p["spec"]))
    overlaps = []
    for p in train + val:
        g = ngrams(body_text(p["spec"]))
        overlaps.append(len(g & test_grams) / max(1, len(g)))
    report = dict(
        n_train=len(train), n_train_unique=len({p["id"] for p in train}), n_val=len(val), n_test=len(test),
        test_excluded=EXCLUDE,
        test_sequential=sum(p["sequential"] for p in test),
        train_by_family=collections.Counter(p["family"] for p in train),
        train_by_difficulty=collections.Counter(p["difficulty"] for p in train),
        ngram8_overlap_max=max(overlaps), ngram8_overlap_mean=sum(overlaps) / len(overlaps),
        n_templates_over_20pct=sum(o > 0.2 for o in overlaps),
    )
    write(os.path.join(a.out_dir, "train.jsonl"), train)
    write(os.path.join(a.out_dir, "val.jsonl"), val)
    write(os.path.join(a.out_dir, "test_verilogeval.jsonl"), test)
    with open(os.path.join(a.out_dir, "data_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
