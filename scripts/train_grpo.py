"""GRPO training with simulator rewards (TRL GRPOTrainer + LoRA + vLLM colocate).

  torchrun --nproc_per_node 1 scripts/train_grpo.py --run_name R0 --reward binary

Experiments map to flags:
  R0  --reward binary
  E1  --reward {compile_credit,partial,binary_synth}   (optionally --format_weight 0.1)
  E2  --train_file data/train_curriculum.jsonl --no_shuffle
  E3  --train_file data/train_filtered.jsonl
  E5  --think 0
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from verirl.prompts import build_messages  # noqa: E402
from verirl.reward import VARIANTS, make_reward_funcs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--train_file", default="data/train.jsonl")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_root", default=os.path.join(os.environ.get("SCRATCH", "."), "verirl_runs"))
    ap.add_argument("--reward", default="binary", choices=VARIANTS)
    ap.add_argument("--format_weight", type=float, default=0.0)
    ap.add_argument("--think", type=int, default=1)
    ap.add_argument("--no_shuffle", action="store_true", help="keep file order (curriculum)")
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--prompts_per_step", type=int, default=16)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--max_completion_length", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-5)
    # 0 = no KL penalty: skips the reference-model pass (which OOMs on a 48 GB GPU
    # because TRL scores the whole 128-completion batch at once); also TRL's default.
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--loss_type", default="grpo")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vllm", type=int, default=1)
    ap.add_argument("--vllm_mem", type=float, default=0.35)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"],
                    help="float16 for T4/RTX6000 (no bf16); LoRA weights stay fp32 either way")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    rows = [json.loads(l) for l in open(a.train_file)]
    ds = Dataset.from_list([dict(prompt=build_messages(r["spec"], think=bool(a.think)),
                                 ref_sv=r["ref_sv"], test_sv=r["test_sv"], id=r["id"]) for r in rows])

    out_dir = os.path.join(a.out_root, a.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    completions_per_step = a.prompts_per_step * a.num_generations
    assert completions_per_step % a.micro_batch == 0
    cfg = dict(
        output_dir=out_dir, run_name=a.run_name, seed=a.seed,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=10,
        max_steps=a.max_steps, per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=completions_per_step // a.micro_batch,
        num_generations=a.num_generations, max_prompt_length=1024,
        max_completion_length=a.max_completion_length, temperature=a.temperature,
        beta=a.beta, loss_type=a.loss_type, gradient_checkpointing=True,
        bf16=(a.dtype == "bfloat16"), fp16=(a.dtype == "float16"),
        logging_steps=1, save_steps=a.save_steps, save_total_limit=10, report_to="none",
        remove_unused_columns=False, log_completions=True, num_completions_to_print=1,
        model_init_kwargs={"torch_dtype": getattr(torch, a.dtype)},
        use_vllm=bool(a.vllm),
    )
    if a.vllm:
        cfg.update(vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem)
    if a.no_shuffle:
        cfg["shuffle_dataset"] = False
    args = GRPOConfig(**cfg)

    log_path = os.path.join(out_dir, "train_log.jsonl")

    class JsonlLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs and state.is_world_process_zero:
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    peft = LoraConfig(r=a.lora_r, lora_alpha=a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(model=a.model, reward_funcs=make_reward_funcs(a.reward, a.format_weight, bool(a.think)),
                          args=args, train_dataset=ds, peft_config=peft, callbacks=[JsonlLogger()])
    trainer.train()
    trainer.save_model(os.path.join(out_dir, "final"))
    print("saved", os.path.join(out_dir, "final"))


if __name__ == "__main__":
    main()
