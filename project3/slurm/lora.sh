#!/bin/bash
# Workers for lora.py: each array task takes unfinished jobs of the given stages (lock files) and
# exits when none are left, so the bill is the real elapsed time; --time is the cost cap.
# usage: sbatch --array=1-N --time=HH:MM:SS slurm/lora.sh stage [stage ...]
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --job-name=nlp3-lora
#SBATCH --output=logs/lora_%A_%a.out
source slurm/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python lora.py "$@"
