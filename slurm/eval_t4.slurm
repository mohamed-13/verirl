#!/bin/bash
# Same as eval.slurm but on a T4 (fp16). Usage identical:
#   sbatch slurm/eval_t4.slurm --data data/test_verilogeval.jsonl --run_name B0_zeroshot --n 1 --temperature 0
#SBATCH --job-name=verirl-eval-t4
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --output=logs/%x-%j.out

source slurm/env.sh
python scripts/eval.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --dtype half --gpu_mem 0.9 "$@"
