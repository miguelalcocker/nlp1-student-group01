#!/bin/bash
# 10-minute GPU check: torch sees the GPU, and a LoRA smoke run gives the A100 training rate.
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --job-name=nlp3-check
#SBATCH --output=logs/check_%j.out
source slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
.venv/bin/python lora.py smoke rate
.venv/bin/python test_lm.py qwen2.5-0.5b
