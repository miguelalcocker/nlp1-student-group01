#!/bin/bash
# Dipper paraphrases of the robustness sample (T5-XXL, fp16, ~23 GB) and the mutual-entailment check.
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:30:00
#SBATCH --job-name=nlp3-para
#SBATCH --output=logs/para_%j.out
source slurm/env.sh
.venv/bin/python -c "import nltk; nltk.download('punkt_tab', download_dir='$NLTK_DATA')"
.venv/bin/python robust.py paraphrase
.venv/bin/python robust.py check
