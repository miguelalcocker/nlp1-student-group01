# AI assistance

The course asks us to record what we delegate to assistants and to disclose it in the blog post.
We used Claude Code (Anthropic) as the assistant. In this project the assistant did most of the
work below, from 2026-11-28 to 2026-12-06: a group member set the goals and constraints and asked
it to decide the experimental design itself, and followed the results as they came in. The whole
group reviewed the code, results, slides and documents, and its questions led to the revisions listed
below.

| Delegated to the assistant | Group input | How it was checked |
|---|---|---|
| Experimental design for Q1-Q5: which models, framings, demonstration settings, decoders, LoRA settings, robustness sets and Q5 analyses to run, and in what order | A group member set the goals (same protocol and rigour as projects 1 and 2), the deadlines and the compute rules, and left the design decisions to the assistant; decisions were reported to the group member as they were made | The protocol (tuning set, folds, test) is project 2's code; the README states every choice and why |
| Code: `llm/` (LLM classifier, prompts, demonstrations), `run.py`, `lora.py`, `robust.py`, `robust_p2.py`, `baselines_export.py`, `analyse.py`, `figures.py`, `slurm/` | Reviewed by the group | `test_lm.py` (option scoring against a reference implementation); P2 systems retrained for the robustness sets match their CV fits (fold 0, within 0.3 pp); CV estimates match the tuning sample |
| Precision decision (fp32 weights with TF32 instead of the course's bf16) | Reported to a group member | `test_lm.py`: bf16 flipped 1.6% of predictions with batch padding |
| Running the experiments: workers on our GPU server (tmux), jobs on Snellius submitted over ssh from outside the cluster (never an agent on the cluster), merging results, restarting after a crash (a bug in the demonstration-order code, fixed) and after Snellius refused ssh for several hours | A group member gave access to both machines and the Snellius account rules | Every run is a JSON in `results/` with its job; failed jobs are logged and rerun; LoRA runs repeated on two GPUs agree within seed noise |
| Analysis and the numbers in the README and the slides | Reviewed by the group | `results/analysis_q*.txt` regenerate every number; each slide number was re-read from them (two corrected) |
| Figures and the first draft of the slide deck | Format of project 2's deck; reviewed by the group | As above |
| The README, this file and a study guide for the oral (kept outside this repository) | Requested by a group member; reviewed by the group | Numbers copied from `results/` |
| Answers to the group's design questions (2026-12-03): two checks run to answer them (LoRA with demonstrations; Qwen3 and Qwen3.5), the Q2 resources table corrected to compare equal data sizes, literature numbers for cross-encoders | Questions from the group | `results/analysis_checks.txt`; DeBERTa-v3 number from its model card and paper |
| Revisions after the group's review (2026-12-04 to 2026-12-06): the claim about newer Qwen models weakened to what the check shows (one setting, not a ranking: the group questioned it); slide figures redrawn (legends off the data, one colour per seed, readable legends); code link and this file added to the first slide | Questions and layout review by the group | Each slide re-rendered and checked; wording re-read against `results/analysis_checks.txt` |
| Git commits in the private draft repository, and the update of this file in the course fork after the group's review (made under a group member's git identity, at that member's request, without an assistant co-author line); the group member committed the project folder to the fork | A group member asked for this | Commit messages shown to the group member |

We remain responsible for all of this work, and each member has to be able to explain it.
