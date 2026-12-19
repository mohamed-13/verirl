"""B5: rejection-sampling fine-tuning (SFT on the model's own passing answers).

  python scripts/train_sft.py --data data/rft_sft.jsonl --run_name B5_rft
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--data", default="data/rft_sft.jsonl")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_root", default=os.path.join(os.environ.get("SCRATCH", "."), "verirl_runs"))
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    out_dir = os.path.join(a.out_root, a.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    ds = load_dataset("json", data_files=a.data, split="train")
    args = SFTConfig(output_dir=out_dir, num_train_epochs=a.epochs, learning_rate=a.lr,
                     per_device_train_batch_size=2, gradient_accumulation_steps=8, bf16=True,
                     logging_steps=5, save_strategy="no", report_to="none", seed=a.seed,
                     max_length=2048,
                     model_init_kwargs={"torch_dtype": torch.bfloat16})
    peft = LoraConfig(r=a.lora_r, lora_alpha=a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=a.model, args=args, train_dataset=ds, peft_config=peft)
    trainer.train()
    trainer.save_model(os.path.join(out_dir, "final"))
    print("saved", os.path.join(out_dir, "final"))


if __name__ == "__main__":
    main()
