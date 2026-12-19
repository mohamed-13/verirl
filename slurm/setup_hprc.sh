#!/bin/bash
# One-time setup on an HPRC LOGIN node (needs internet). Run from the repo root:
#   bash slurm/setup_hprc.sh
# Installs Miniforge + a conda env under $SCRATCH, the Verilog tools, Python
# packages, VerilogEval, and the model weights. Takes ~20-30 min.
set -euo pipefail

: "${SCRATCH:?SCRATCH is not set (are you on HPRC?)}"
CONDA_DIR="$SCRATCH/miniforge3"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -d "$CONDA_DIR" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR"
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^verirl "; then
  conda create -y -n verirl python=3.11
fi
conda activate verirl
conda install -y -c conda-forge iverilog yosys
export PIP_CACHE_DIR="$SCRATCH/pip-cache"
# Pin the Hugging Face stack to versions vLLM 0.9.2 / TRL 0.19.1 were built for
# (unpinned pip pulls transformers 5.x and huggingface-hub 2.x, which break them).
pip install "vllm==0.9.2" "trl==0.19.1" "peft==0.16.0" "transformers==4.53.2" \
  "huggingface-hub>=0.30,<1.0" "tokenizers>=0.21,<0.22" "datasets==3.6.0" \
  pandas matplotlib pytest

export HF_HOME="$SCRATCH/hf"
[ -d "$SCRATCH/verilog-eval" ] || git clone --depth 1 https://github.com/NVlabs/verilog-eval "$SCRATCH/verilog-eval"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-Coder-1.5B-Instruct'))"

# environment file sourced by every Slurm job
cat > "$REPO/slurm/env.sh" <<EOF
source "$CONDA_DIR/etc/profile.d/conda.sh"
conda activate verirl
export HF_HOME="$SCRATCH/hf"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# keep every compiler/cache directory out of the small /home quota
export XDG_CACHE_HOME="$SCRATCH/.cache"
export TRITON_CACHE_DIR="$SCRATCH/.cache/triton"
export VLLM_CACHE_ROOT="$SCRATCH/.cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/.cache/inductor"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_CACHE_DIR="$SCRATCH/pip-cache"
cd "$REPO"
mkdir -p logs results
EOF

echo "--- versions"
iverilog -V 2>&1 | head -1
yosys -V
python -c "import torch, vllm, trl, peft, transformers; print('torch', torch.__version__, '| vllm', vllm.__version__, '| trl', trl.__version__, '| peft', peft.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
echo "Setup done. Next: python scripts/build_data.py --verilog_eval_dir \$SCRATCH/verilog-eval"
