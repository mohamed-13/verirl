#!/bin/bash
# FALLBACK ONLY (if A100/H100 queues are hopeless). GRPO on one T4 with
# reduced settings: fp16, micro-batch 4, 512-token answers, 150 steps.
# Results are NOT directly comparable to A100 runs (different settings): if
# you use this, run every compared experiment with this same script.
#   sbatch slurm/train_grpo_t4.slurm --run_name R0_t4 --reward binary
#SBATCH --job-name=verirl-grpo-t4
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --output=logs/%x-%j.out

source slurm/env.sh
torchrun --nproc_per_node 1 --master_port $((20000 + RANDOM % 20000)) scripts/train_grpo.py \
  --dtype float16 --micro_batch 4 --max_completion_length 512 --vllm_mem 0.3 \
  --max_steps 150 --save_steps 25 "$@"
