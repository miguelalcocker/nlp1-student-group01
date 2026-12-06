#!/bin/bash
# One-off: install uv and the locked environment, download MNLI and the models (CPU node, ~16 SBU/h).
#SBATCH --partition=rome
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --job-name=nlp3-setup
#SBATCH --output=logs/setup_%j.out
source slurm/env.sh
mkdir -p $HF_HOME $UV_CACHE_DIR
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen
.venv/bin/python -c "
from llm.data import load_mnli; d = load_mnli(); print({k: len(v) for k, v in d.items()})
from huggingface_hub import snapshot_download
for m in ['Qwen/Qwen2.5-0.5B-Instruct']:
    print(snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja']))
"
