#!/bin/bash
# Usage: sbatch slurm/train_grpo.slurm --run_name R0 --reward binary
#SBATCH --job-name=verirl-grpo
#SBATCH --time=10:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/%x-%j.out

source slurm/env.sh
torchrun --nproc_per_node 1 --master_port $((20000 + RANDOM % 20000)) scripts/train_grpo.py "$@"
