# Running the experiments on TAMU HPRC (Slurm)

This is the runbook used for the results in the main README. Runs write to `results/`; the copies committed in this repo are under `report_data/results/`.

## 0. Copy to HPRC
From this PC (on campus or VPN, with Duo):
```bash
scp -r verirl NETID@grace.hprc.tamu.edu:/scratch/user/NETID/
```
(Or upload through the HPRC OnDemand portal's file browser.) Then `ssh` in and `cd $SCRATCH/verirl`.

## 1. Setup + verify the reward
```bash
bash slurm/setup_hprc.sh                     # login node, once (~20-30 min)
source slurm/env.sh
python scripts/build_data.py --verilog_eval_dir $SCRATCH/verilog-eval
python -m pytest tests -q
sbatch slurm/cpu.slurm python scripts/sanity_check.py
```
`logs/verirl-cpu-*.out` must end with **ALL CHECKS PASSED** before any training.

## 2. Baselines (inference only; submit all at once)
```bash
T=data/test_verilogeval.jsonl
sbatch slurm/eval.slurm --data $T --run_name B0_zeroshot   --n 1  --temperature 0
sbatch slurm/eval.slurm --data $T --run_name B0_nothink    --n 1  --temperature 0 --think 0
sbatch slurm/eval.slurm --data $T --run_name B1_fewshot    --n 1  --temperature 0 --fewshot
sbatch slurm/eval.slurm --data $T --run_name B2_passk      --n 64 --temperature 0.8
sbatch slurm/eval.slurm --data $T --run_name B3_repair     --n 1  --temperature 0 --repair_rounds 2
# base model on the training set (8 samples each) -> filtering, curriculum, RFT data
sbatch slurm/eval.slurm --data data/train.jsonl --run_name base_train_n8 --n 8 --temperature 1.0 --strict
```
When `base_train_n8` finishes:
```bash
python scripts/make_variants.py --samples results/base_train_n8/samples.jsonl
sbatch slurm/sft.slurm --data data/rft_sft.jsonl --run_name B5_rft
```
First RL run, short timing test, then full:
```bash
sbatch slurm/train_grpo.slurm --run_name R0_timing --reward binary --max_steps 20
sbatch slurm/train_grpo.slurm --run_name R0 --reward binary --max_steps 300
```

## 3. Improvements in parallel
```bash
sbatch slurm/train_grpo.slurm --run_name E1_compile --reward compile_credit
sbatch slurm/train_grpo.slurm --run_name E1_partial --reward partial
sbatch slurm/train_grpo.slurm --run_name E1_synth   --reward binary_synth
sbatch slurm/train_grpo.slurm --run_name E2_curriculum --train_file data/train_curriculum.jsonl --no_shuffle
sbatch slurm/train_grpo.slurm --run_name E3_filtered   --train_file data/train_filtered.jsonl
sbatch slurm/train_grpo.slurm --run_name E5_nothink    --think 0 --max_completion_length 512
```
Evaluate any run (pick checkpoints on **val**, report **test** only for the chosen one):
```bash
R=$SCRATCH/verirl_runs
sbatch slurm/eval.slurm --data data/val.jsonl --run_name R0_val --adapter $R/R0/final
sbatch slurm/eval.slurm --data data/test_verilogeval.jsonl --run_name R0_test --adapter $R/R0/final
sbatch slurm/eval.slurm --data data/test_verilogeval.jsonl --run_name R0_passk --adapter $R/R0/final --n 64 --temperature 0.8
```
For `--think 0` runs, add `--think 0` to their evals too. Best recipe → rerun with `--seed 1` and `--seed 2`.

## Outputs
- `results/runs.csv`: one row per eval (the results table for the slides)
- `results/<run>/summary.json`, `samples.jsonl`: per-sample status/code (examples, error taxonomy)
- `$SCRATCH/verirl_runs/<run>/train_log.jsonl`: reward/loss/length per step (training curves)

## Which GPU for what
- **Evaluation (all baselines, checkpoint evals):** T4 is fine. Use `slurm/eval_t4.slurm` with the same arguments as `eval.slurm` (it adds `--dtype half`).
- **Training (GRPO, SFT):** A100/H100 via `train_grpo.slurm` / `sft.slurm`.
- **Fallback only:** `slurm/train_grpo_t4.slurm` (fp16, smaller batches, 512-token answers, 150 steps). Don't mix T4 and A100 training runs in one comparison table.
- **Sanity check:** CPU only (`cpu.slurm`).

## Notes
- Default GPU request is `gpu:a100:1` (Grace/FASTER). On ACES use `gpu:h100:1`. Add `#SBATCH --account=...` if required.
- The `t4` gres name may differ per cluster; check with `sinfo -p gpu -o "%20N %15G"`.
- Out of memory in training → `--micro_batch 8` or `--vllm_mem 0.3`. vLLM trouble → `--vllm 0` (slower).
- Pinned versions: vllm 0.9.2, trl 0.19.1, peft 0.16.0.
