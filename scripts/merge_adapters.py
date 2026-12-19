"""Merge trained LoRA adapters into standalone models for evaluation.

vLLM's LoRA kernel fails to compile on our T4 evaluation jobs, so evaluation
loads a merged model instead of applying the adapter at inference time.

  python scripts/merge_adapters.py --runs R0 E1_partial E1_compile E2_curriculum E3_filtered B5_rft
"""
import argparse
import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    scratch = os.environ.get("SCRATCH", ".")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--runs", nargs="+",
                    default=["R0", "E1_partial", "E1_compile", "E2_curriculum", "E3_filtered", "B5_rft"])
    ap.add_argument("--root", default=os.path.join(scratch, "verirl_runs"))
    ap.add_argument("--out_root", default=os.path.join(scratch, "verirl_merged"))
    a = ap.parse_args()
    os.makedirs(a.out_root, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)

    for run in a.runs:
        out = os.path.join(a.out_root, run)
        if os.path.exists(os.path.join(out, "config.json")):
            print(run, "already merged:", out, flush=True)
            continue
        base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32, low_cpu_mem_usage=True)
        before = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
        adapter = os.path.join(a.root, run, "final")
        model = PeftModel.from_pretrained(base, adapter).merge_and_unload(safe_merge=True)
        after = model.model.layers[0].self_attn.q_proj.weight.detach()
        change = (after - before).norm().item()
        if change == 0:
            raise RuntimeError(f"{run}: merging did not change the checked weights")

        tmp = out + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        model.to(torch.bfloat16).save_pretrained(tmp, safe_serialization=True)
        tok.save_pretrained(tmp)
        os.rename(tmp, out)
        print(f"{run} merged: {out} | layer-0 q_proj weight change={change:.4f}", flush=True)
        del model, base


if __name__ == "__main__":
    main()
