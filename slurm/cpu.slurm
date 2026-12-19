#!/bin/bash
# CPU-only job, e.g. the reward sanity check:  sbatch slurm/cpu.slurm python scripts/sanity_check.py
#SBATCH --job-name=verirl-cpu
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

source slurm/env.sh
"$@"
