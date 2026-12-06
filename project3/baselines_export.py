"""Projects 1 and 2's fold accuracies, for the comparisons of Q3.

Usage (from project 2's directory, with its environment):
    python /path/to/project3/baselines_export.py P1_RESULTS OUT.json

Writes {system: [15 accuracies ordered by (CV seed, fold)]}: the same premise-grouped folds as
project 3's final-cv and lora-cv stages.
"""
import json
import os
import sys
from pathlib import Path

sys.path[0] = os.getcwd()       # project 2's run.py and analyse.py, not this directory's
import analyse          # project 2's
import run              # project 2's

analyse.P1_RESULTS = Path(sys.argv[1])
out = {k: v.tolist() for k, v in analyse.project1().items()}
for name in ("rnn", "rnn-random", "pool", "pool-random", "rnn-hyp", "pool-hyp"):
    jobs = sorted(run.cv(run.MAIN[name]), key=lambda j: (j["seed"], j["fold"]))
    out[f"p2 {name}"] = [json.loads((run.RESULTS / "fits" / f"{run.key(j)}.json").read_text())["accuracy"] for j in jobs]
assert all(len(v) == 15 for v in out.values()), {k: len(v) for k, v in out.items()}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
print({k: round(100 * sum(v) / 15, 2) for k, v in out.items()})
