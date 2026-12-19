#!/bin/bash
# Usage: sbatch slurm/sft.slurm --data data/rft_sft.jsonl --run_name B5_rft
#SBATCH --job-name=verirl-sft
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/%x-%j.out

source slurm/env.sh
python scripts/train_sft.py "$@"
