"""Derive training files from base-model samples on the training set.

  python scripts/make_variants.py --samples results/base_train_n8/samples.jsonl

Writes:
  data/train_filtered.jsonl    (E3) only problems the base model solves sometimes (0 < rate < 1)
  data/train_curriculum.jsonl  (E2) easy -> hard: template difficulty, then base pass rate (high first)
  data/rft_sft.jsonl           (B5) the model's own passing answers, <= 2 distinct per problem
  data/train_passrates.json    per-problem base pass rate (for the slides)
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from verirl.prompts import build_messages  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--train_file", default="data/train.jsonl")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--think", type=int, default=1)
    ap.add_argument("--rft_per_problem", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = [json.loads(l) for l in open(a.train_file)]
    passed, total, good = defaultdict(int), defaultdict(int), defaultdict(list)
    for l in open(a.samples):
        s = json.loads(l)
        total[s["id"]] += 1
        if s["status"] == "pass" and not s.get("cheat"):
            passed[s["id"]] += 1
            good[s["id"]].append(s["text"])
    rate = {i: passed[i] / total[i] for i in total}
    missing = {r["id"] for r in rows} - set(rate)
    assert not missing, f"{len(missing)} training problems have no samples"

    def dump(name, data):
        with open(os.path.join(a.out_dir, name), "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")

    filt = [r for r in rows if 0 < rate[r["id"]] < 1]
    dump("train_filtered.jsonl", filt)

    shuffled = rows[:]
    rng.shuffle(shuffled)  # random tie-break
    cur = sorted(shuffled, key=lambda r: (r["difficulty"], -rate[r["id"]]))
    dump("train_curriculum.jsonl", cur)

    sft, seen = [], set()
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        uniq = list(dict.fromkeys(good[r["id"]]))
        rng.shuffle(uniq)
        for t in uniq[: a.rft_per_problem]:
            sft.append({"messages": build_messages(r["spec"], think=bool(a.think)) + [{"role": "assistant", "content": t}]})
    dump("rft_sft.jsonl", sft)

    with open(os.path.join(a.out_dir, "train_passrates.json"), "w") as f:
        json.dump(rate, f)
    uniq_ids = set(rate)
    print(json.dumps(dict(
        unique_problems=len(uniq_ids),
        never_solved=sum(rate[i] == 0 for i in uniq_ids),
        always_solved=sum(rate[i] == 1 for i in uniq_ids),
        filtered_rows=len(filt), rft_examples=len(sft)), indent=2))


if __name__ == "__main__":
    main()
