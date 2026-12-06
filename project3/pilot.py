"""Pilot: does the classifier run end to end, how fast, and how do the framings compare at first sight?

Usage: python pilot.py MODEL [N]. Uses N tuning-set pairs (balanced, fixed seed); nothing here is
used for selection beyond deciding what the real search should include.
"""
import json
import sys
import time

import numpy as np

from llm import prompts
from llm.data import carve_tuning_set, load_mnli
from llm.lm import LM

name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600
data = load_mnli()
train = data["train"]
pool, tune = carve_tuning_set(train.promptID.to_numpy())
rng = np.random.default_rng(0)
items = np.concatenate([rng.choice(tune[train.label.to_numpy()[tune] == y], n // 3, replace=False) for y in range(3)])
items = rng.permutation(items)
df = train.iloc[items]
y = df.label.to_numpy()
# three demonstrations, one per label, from the CV pool
demo_idx = [rng.choice(pool[train.label.to_numpy()[pool] == c]) for c in range(3)]
demos = [(train.premise[i], train.hypothesis[i], int(train.label[i])) for i in rng.permutation(demo_idx)]

lm = LM(name)
rows = []
for framing in prompts.FRAMINGS:
    for k, d in ((0, ()), (3, demos)):
        msgs = [prompts.messages(framing, p, h, d) for p, h in zip(df.premise, df.hypothesis)]
        t = time.time()
        lp = lm.score(msgs, list(prompts.FRAMINGS[framing]["answers"])).numpy()
        t_score = time.time() - t
        t = time.time()
        texts = lm.generate(msgs, max_new_tokens=10)
        t_gen = time.time() - t
        pred_gen = np.array([prompts.parse(framing, s) for s in texts])
        mass = np.exp(lp).sum(1)
        row = dict(model=name, framing=framing, k=k, n=len(y),
                   acc_score=float((lp.argmax(1) == y).mean()), mass_median=float(np.median(mass)),
                   pred_dist_score=np.bincount(lp.argmax(1), minlength=3).tolist(),
                   acc_gen=float((pred_gen == y).mean()), invalid_gen=float((pred_gen == -1).mean()),
                   pred_dist_gen=np.bincount(pred_gen + 1, minlength=4).tolist(),
                   agree=float((pred_gen == lp.argmax(1)).mean()),
                   sec_score=round(t_score, 1), sec_gen=round(t_gen, 1), example=texts[:3])
        print(json.dumps(row), flush=True)
        rows.append(row)
with open(f"results/pilot_{name}.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
