"""score() (shared prompt cache) must match score_full() (one sequence per answer).

In float32 the two must agree to ~1e-3; in bfloat16 they differ by rounding, which matters only
for options with tiny probability, so we also report the difference in renormalised probabilities."""
import sys

import numpy as np
import torch

from llm import prompts as P
from llm.data import load_mnli
from llm.lm import LM

tr = load_mnli()["train"].iloc[:64]
for name in sys.argv[1:] or ["qwen2.5-0.5b"]:
    for dtype in (torch.float32, torch.bfloat16):
        lm = LM(name, dtype=dtype)
        for f in P.FRAMINGS:
            demos = [(tr.premise[60], tr.hypothesis[60], 0), (tr.premise[61], tr.hypothesis[61], 2)]
            msgs = [P.messages(f, p, h, demos if i % 2 else ()) for i, (p, h) in enumerate(zip(tr.premise, tr.hypothesis))]
            ans = list(P.FRAMINGS[f]["answers"])
            a, b = lm.score(msgs, ans).numpy(), lm.score_full(msgs, ans).numpy()
            pa, pb = (np.exp(x - np.logaddexp.reduce(x, 1, keepdims=True)) for x in (a, b))
            print(name, str(dtype)[6:], f, "max|dlogp| %.4f" % np.abs(a - b).max(), "max|dprob| %.4f" % np.abs(pa - pb).max(),
                  "argmax agree", float((a.argmax(1) == b.argmax(1)).mean()), flush=True)
        del lm
