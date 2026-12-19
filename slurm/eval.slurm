#!/bin/bash
# Usage: sbatch slurm/eval.slurm --data data/test_verilogeval.jsonl --run_name B0_zeroshot --n 1 --temperature 0
#SBATCH --job-name=verirl-eval
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/%x-%j.out
# Grace/FASTER: gpu:a100:1 · ACES: gpu:h100:1 · add --account=<your account> if HPRC asks for one.

source slurm/env.sh
python scripts/eval.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct "$@"
