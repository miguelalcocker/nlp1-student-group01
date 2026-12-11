# NLP1 Project 3: MultiNLI with small instruction-tuned LLMs, prompted and LoRA-tuned

Slides: [`slides/slides.pdf`](slides/slides.pdf), one per question. AI assistance: [`AI_USE.md`](AI_USE.md).

The protocol is that of projects 1 and 2, so every system can be compared with theirs fold by fold:
- the same 10% tuning set, carved by premise (`carve_tuning_set`, seed 2026); every choice (prompt,
  demonstrations, decoding, LoRA settings) is made on a fixed sample of 3,000 of its pairs;
- the same premise-grouped 5-fold cross-validation of the rest (the CV pool), repeated with seeds
  0, 1, 2: 15 held-out folds;
- the same Bayesian correlated t-test with a region of practical equivalence of ±1 pp;
- `validation_matched` / `validation_mismatched` and the robustness sets used only for reporting.

## Results in one table

| System | CV accuracy % (15 folds) | MNLI-m / mm | SNLI | ANLI | HANS (2-way) |
|---|---|---|---|---|---|
| P1 best (overlap features, siamese) | 64.53 ± 0.27 | | | | |
| P2 embed-and-pool | 65.17 ± 0.21 | 65.1 / 65.8 | 53.6 | 28.8 | 51.0 |
| Qwen2.5-0.5B-Instruct, 0-shot | 66.13 ± 0.24 | 65.6 / 68.1 | 78.9 | 32.2 | 63.8 |
| P2 BiLSTM | 72.41 ± 0.21 | 72.0 / 72.9 | 62.2 | 27.3 | 50.7 |
| OLMo-2-1B-Instruct, 1 demonstration per label | 74.98 ± 1.30 | 75.7 / 75.8 | 82.5 | 33.7 | 64.4 |
| Qwen2.5-1.5B-Instruct, 0-shot | 76.95 ± 0.14 | 78.3 / 79.2 | **84.9** | **39.8** | **69.6** |
| Qwen2.5-0.5B-Instruct + LoRA | **86.85 ± 0.16** | **86.8 / 87.1** | 83.7 | 31.7 | 65.0 |

± SD over the 15 folds. Correlated t-test, ROPE 1 pp: every pair has P(the better one wins) ≥ 0.98,
except Qwen 1.5B 0-shot vs OLMo 1-shot (+2.0 pp, P 0.89, P(tie) 0.11) and Qwen 0.5B 0-shot vs P2 pool
(+0.96 pp, P(tie) 0.62). Full output: `results/analysis_q3.txt`,
`results/analysis_q4.txt`.

## Files

| Path | Contents |
|---|---|
| `llm/data.py`, `llm/stats.py` | MNLI, tuning set, grouped folds, correlated t posterior (copied from project 2) |
| `llm/lm.py` | A chat LLM as a classifier: `score` (log-probability of each complete answer, shared prompt cache) and `generate` (free generation, parsed) |
| `llm/prompts.py` | The four framings, instruction variants, demonstrations as chat turns, the response parser |
| `llm/demos.py` | Demonstration sets: random (seeded choice and order, all 6 orders for one per label) and most similar (TF-IDF) |
| `run.py` | Prompting experiments as stages (Q1 grid, final CV, validation, robustness, A100 bench) |
| `lora.py` | LoRA training (own loop, peft) and its stages (Q2 search, training size, final CV) |
| `robust.py` | Robustness sets: SNLI, ANLI, HANS; Dipper paraphrases and their mutual-entailment check |
| `robust_p2.py`, `baselines_export.py` | Project 2's systems on the robustness sets; P1/P2 fold accuracies (run from project 2's directory) |
| `analyse.py` | Prints every number on the slides (`q1` ... `q5`), saved in `results/analysis_q*.txt` |
| `figures.py` | The slide figures (`results/figures/`) |
| `test_lm.py` | `score` against the one-sequence-per-answer reference, in fp32 and bf16 |
| `pilot.py` | The first 600-pair pilot (bf16; superseded) |
| `slurm/` | Snellius job scripts: array workers that take unfinished jobs (lock files) and exit, so `--time` is a cost cap |
| `data/paraphrases.jsonl` | The 1,200 paraphrased pairs (and their check columns); `paraphrases_snellius.jsonl` is an independent second sample, not used |
| `results/fits/`, `results/lora/` | One JSON per run (job, metrics; LoRA: learning curve, time, memory) |

Per-item predictions (`results/preds/`) and the adapters (`lora/`) are kept on the GPU server
(about 1 GB) and are not in the repository.

## Design and why

**An LLM as a classifier (all questions).** The prediction is the most probable complete answer:
`log p(answer tokens + end-of-turn | prompt)` for the three answers of the framing. Every item gets a
valid label and a probability, which Q5 needs. It equals greedy decoding within 0.2 pp, and free
generation is still compared in Q1. Inference uses float32 weights with TF32 matrix products: in
bfloat16 the option log-probabilities of an item changed by up to 1.1 nats with the padding of its
batch, and 1.6% of predictions flipped (`test_lm.py`).

**Q1 prompting.** 224 settings on the tuning sample:
- four answer framings (A/B/C, the label word, yes/maybe/no, GPT-3's True/False/Neither) for four
  models (Qwen2.5 0.5B and 1.5B, OLMo-2 1B, SmolLM2 360M), 0 and 1 demonstration per label;
- three instruction wordings;
- 1-8 demonstrations per label, random (3 draws) or most similar (TF-IDF);
- all 6 orders of three sets of one demonstration per label;
- greedy, sampled (T 0.3-1, top-p 0.9/1) and 5-vote decoding.

The answer format matters most and its best value depends on the model. Demonstrations help letter
and word answers, not yes/maybe/no, and order alone moves letter prompts between 35 and 64%. OLMo-2
is the second family: same size range, and open training data. Llama 3.2 (gated) was not added:
it would be a third family without a new question.

**Q2 LoRA.** Qwen2.5-0.5B-Instruct, yes/maybe/no prompt, loss on the answer tokens.
- Starting from the course's settings, 16 one-at-a-time changes (3 seeds each) all stay within
  [-1.4, +0.7] pp.
- Training size 1k -> 256k pairs gives +8.7 pp.
- At 64k the best changes are combined: rank 32, alpha 64, all projections, 84.7%.
- Final: that setting trained on each fold's full training part (282k pairs, 25 min, 29 GB peak on an A100).
- `results/analysis_q2.txt`.

**Q3 comparison.**
- Zero-shot systems are scored once on the whole pool: an item's prediction does not depend on the
  fold.
- The few-shot system draws new demonstrations from each training fold and is scored on 5,000 pairs
  per fold.
- LoRA is trained per fold.
- Inference cost was measured for all systems on one unshared A100 (`bench` stage).

**Q4 robustness.**
- **Sets:** SNLI test (another domain), ANLI R1-R3 test (adversarial to MNLI-trained models), HANS
  (30k, lexical-overlap heuristics, 2-way).
- **Paraphrases:** Dipper paraphrases of 1,200 balanced validation-matched pairs, premise or
  hypothesis side, lexical diversity 40 and 80.
- **Quality check:** a paraphrase is faithful if a strong NLI model that is not ours
  (DeBERTa-v3-large, MNLI+FEVER+ANLI+LingNLI+WANLI) finds mutual entailment. Robustness is measured
  on faithful paraphrases only, against the same items unchanged.
- **Models:** for LoRA and P2, the fold-0 models of the 3 CV seeds.

**Q5 not misleading users.**
- Calibration (ECE), and a temperature fitted on the tuning sample.
- Selective prediction: accuracy of the most confident fraction.
- Agreement between two different systems as a reliability signal and a shift alarm.
- `results/analysis_q5.txt`.

**Checks added after the main runs** (`python run.py check-lora-fewshot check-newer`,
`python analyse.py checks` → `results/analysis_checks.txt`):
- demonstrations in the LoRA adapter's prompt cost 0.8-1.0 pp and make inference 3-5× slower;
- newer Qwen generations (Qwen3 0.6B/1.7B, Qwen3.5 0.8B/2B), 0-shot, default instructions,
  thinking off: best framing 47.4/71.7 and 55.8/74.6, against Qwen2.5's 62.4/76.9. That is one
  setting, not a ranking of the generations: no prompt search, demonstrations, thinking mode or
  fine-tuning for them. We kept Qwen2.5 because it is the course's model.

## Blog post (`../blog/`, post `2026-12-11-group01.md`)

The post follows one thread through the three projects: MNLI's word-overlap shortcut.
- `python blog.py overlap hans examples size` writes `results/blog_*.txt`; `python blog_figures.py` draws the figures.
- **New runs:**
  - `python lora.py size-fold`: the final LoRA setting on fold 0 with 1k, 4k, 16k and 64k pairs, 3 seeds.
  - `python run.py size-robust`: those adapters, and the untrained model with the same prompt, on MNLI-m, HANS and ANLI. Snellius, about 1.6 GPU-hours.
- **Results:**
  - Before training the model barely follows overlap (HANS entailed 68%, not entailed 60%).
  - After 1k pairs it does: 98% vs 14%.
  - More data repairs only the lexical-overlap pairs (12% at 16k, 71% at 282k).
  - Subsequence and constituent pairs stay below 20% at every size.

## Compute

- **gpuserver2 (one A40, shared):** prompting (Q1 grid, final systems, robustness), Dipper and its
  check, project 2's systems.
- **Snellius (A100 40 GB):**
  - the LoRA search, the final LoRA CV and the A100 bench, about 1,730 SBU;
  - the same LoRA jobs rerun on the A40 differ by 0.15 pp on average (SD 0.5, about seed noise),
    so all LoRA comparisons use Snellius runs only.

To rerun:
```
uv sync --frozen
python run.py framing instruction shots order decoding     # Q1 grid
python lora.py lora1 lorasize lora2                        # Q2
python robust.py paraphrase && python robust.py check      # Q4 paraphrases
python lora.py lora-cv                                     # final LoRA CV, saves adapters
python run.py final-cv final-valid final-robust lora-robust bench
python analyse.py q1 q2 q3 q4 q5 && python figures.py
```
On Snellius: `sbatch --array=1-N --time=HH:MM:SS slurm/lora.sh STAGE` (same for `slurm/run.sh`).
