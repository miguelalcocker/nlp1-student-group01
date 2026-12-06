#!/bin/bash
# Workers for run.py (prompting and evaluation of saved adapters); same pattern as lora.sh.
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --job-name=nlp3-run
#SBATCH --output=logs/run_%A_%a.out
source slurm/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python run.py "$@"
