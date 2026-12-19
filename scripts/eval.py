"""Evaluate a model (optionally + LoRA adapter) on a problem file.

Baselines:
  B0  zero-shot greedy:      --n 1 --temperature 0
  B1  few-shot greedy:       --n 1 --temperature 0 --fewshot
  B2  best-of-N / pass@k:    --n 64 --temperature 0.8
  B3  repair loop:           --n 1 --temperature 0 --repair_rounds 2
Writes results/<run_name>/{samples.jsonl,summary.json} and appends results/runs.csv.

Scoring uses the official VerilogEval criterion (compile + "Mismatches: 0");
strict-mode cheat flags are recorded but not used to fail designs unless --strict.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import comb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from verirl.extract import extract_code, format_ok  # noqa: E402
from verirl.prompts import build_messages, repair_message  # noqa: E402
from verirl.sim import run_sim  # noqa: E402


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def load(path, limit=None):
    rows = [json.loads(l) for l in open(path)]
    # repeated training problems collapse to one for evaluation
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out[:limit] if limit else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--think", type=int, default=1)
    ap.add_argument("--fewshot", action="store_true")
    ap.add_argument("--repair_rounds", type=int, default=0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", min(32, os.cpu_count() or 8))))
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--dtype", default="auto", choices=["auto", "half", "bfloat16"],
                    help="use 'half' on T4/RTX6000 (no bf16 support)")
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    probs = load(a.data, a.limit)
    out_dir = os.path.join(a.out_dir, a.run_name)
    os.makedirs(out_dir, exist_ok=True)

    llm = LLM(model=a.model, enable_lora=bool(a.adapter), max_lora_rank=64, seed=a.seed,
              gpu_memory_utilization=a.gpu_mem, max_model_len=4096, dtype=a.dtype)
    tok = llm.get_tokenizer()
    lora = LoRARequest("adapter", 1, a.adapter) if a.adapter else None
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p if a.temperature > 0 else 1.0,
                        max_tokens=a.max_tokens, seed=a.seed)

    convs = [build_messages(p["spec"], think=bool(a.think), fewshot=a.fewshot) for p in probs]
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
    t0 = time.time()
    outs = llm.generate(texts, sp, lora_request=lora)
    gen_time = time.time() - t0

    samples = []  # one dict per (problem, sample)
    for p, conv, o in zip(probs, convs, outs):
        for j, c in enumerate(o.outputs):
            samples.append(dict(id=p["id"], j=j, text=c.text, conv=conv, p=p, n_tokens=len(c.token_ids),
                                truncated=c.finish_reason == "length"))

    pool = ThreadPoolExecutor(max_workers=a.workers)

    def score(s):
        r = run_sim(extract_code(s["text"]), s["p"]["ref_sv"], s["p"]["test_sv"], strict=a.strict, seed=12345)
        s.update(status=r["status"], cheat=r["cheat"], mismatches=r["mismatches"], samples=r["samples"],
                 log=r["log"][-800:], format_ok=format_ok(s["text"], bool(a.think)))
        return s

    samples = list(pool.map(score, samples))

    # B3: repair loop (feed compiler/simulator feedback back to the model)
    for rnd in range(a.repair_rounds):
        todo = [s for s in samples if s["status"] != "pass"]
        if not todo:
            break
        for s in todo:
            s["conv"] = s["conv"] + [{"role": "assistant", "content": s["text"]},
                                     {"role": "user", "content": repair_message(s)}]
        rtexts = [tok.apply_chat_template(s["conv"], tokenize=False, add_generation_prompt=True) for s in todo]
        rsp = SamplingParams(n=1, temperature=a.temperature, top_p=sp.top_p, max_tokens=a.max_tokens, seed=a.seed + rnd + 1)
        routs = llm.generate(rtexts, rsp, lora_request=lora)
        for s, o in zip(todo, routs):
            s["text"] = o.outputs[0].text
            s["repair_round"] = rnd + 1
        list(pool.map(score, todo))

    # ---- metrics
    by_prob = {}
    for s in samples:
        by_prob.setdefault(s["id"], []).append(s["status"] == "pass")
    seq = {p["id"]: p["sequential"] for p in probs}
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128) if k <= a.n]

    def agg(ids):
        ids = list(ids)
        if not ids:
            return {}
        return {f"pass@{k}": sum(pass_at_k(len(by_prob[i]), sum(by_prob[i]), k) for i in ids) / len(ids) for k in ks}

    st = Counter(s["status"] for s in samples)
    summary = dict(
        run_name=a.run_name, model=a.model, adapter=a.adapter, data=os.path.basename(a.data),
        n_problems=len(probs), n=a.n, temperature=a.temperature, think=a.think, fewshot=a.fewshot,
        repair_rounds=a.repair_rounds, strict=a.strict,
        **agg(by_prob), **{"comb_" + k: v for k, v in agg(i for i in by_prob if not seq[i]).items()},
        **{"seq_" + k: v for k, v in agg(i for i in by_prob if seq[i]).items()},
        compile_rate=1 - (st["compile_error"] + st["no_code"]) / len(samples),
        format_rate=sum(s["format_ok"] for s in samples) / len(samples),
        cheat_flag_rate=sum(bool(s["cheat"]) for s in samples) / len(samples),
        truncated_rate=sum(s["truncated"] for s in samples) / len(samples),
        mean_tokens=sum(s["n_tokens"] for s in samples) / len(samples),
        status_counts=dict(st), gen_seconds=round(gen_time, 1),
    )
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "samples.jsonl"), "w") as f:
        for s in samples:
            s = {k: v for k, v in s.items() if k not in ("p", "conv")}
            f.write(json.dumps(s) + "\n")

    flat = {k: v for k, v in summary.items() if not isinstance(v, dict)}
    csv_path = os.path.join(a.out_dir, "runs.csv")
    fields = ["run_name", "model", "adapter", "data", "n_problems", "n", "temperature", "think", "fewshot",
              "repair_rounds", "strict", "pass@1", "pass@8", "pass@64", "comb_pass@1", "seq_pass@1",
              "compile_rate", "format_rate", "cheat_flag_rate", "truncated_rate", "mean_tokens", "gen_seconds"]
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(flat)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
