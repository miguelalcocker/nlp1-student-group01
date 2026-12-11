"""Prompting experiments. Usage: python run.py stage [stage ...]

A job is (model, prompt, demonstrations, decoder, evaluation set). Each writes
results/fits/<key>.json (metrics) and results/preds/<key>.npz (per-item log-probabilities or
parsed labels), where the key is a hash of the job. Finished jobs are skipped and several workers
can run at once (lock files), as in project 2.

Evaluation sets:
  tune      a fixed sample of TUNE_N pairs of the tuning set (all selection happens here);
  fold      a held-out fold of the premise-grouped 5-fold CV of the pool (seeds 0-2), exactly
            the folds of projects 1 and 2; demonstrations come from that fold's training part;
  pool      the whole CV pool once, for systems without demonstrations (their prediction for
            an item does not depend on the fold, so the 15 fold scores are read off this run);
  validation_matched / validation_mismatched, and the robustness sets of robust.py.
"""
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from llm import demos as D
from llm import prompts as P
from llm.data import carve_tuning_set, grouped_kfold, load_mnli
from llm.lm import LM

RESULTS = Path("results")
TUNE_N, SEEDS, K = 3000, (0, 1, 2), 5

BASE = dict(model="qwen2.5-0.5b", framing="yesno", system=0, k=0, choice="random", choice_seed=0, order_seed=0, perm=None,
            decoder=dict(kind="score"), adapter=None)


def job(split: dict, **changes) -> dict:
    j = dict(BASE, **changes)
    if j["k"] == 0:       # demonstration settings are irrelevant without demonstrations
        j.update(choice="random", choice_seed=0, order_seed=0, perm=None)
    return dict(j, split=split)


TUNE = {"name": "tune"}
FRAMINGS = tuple(P.FRAMINGS)
MODELS = ("qwen2.5-0.5b", "qwen2.5-1.5b", "olmo2-1b", "smollm2-360m")
SAMPLERS = [dict(kind="greedy")] + [dict(kind="sample", T=T, top_p=p, seed=s) for T, p in ((0.3, 1.0), (0.7, 1.0), (1.0, 1.0), (1.0, 0.9))
                                     for s in SEEDS] + [dict(kind="vote", T=0.7, n=5, seed=s) for s in SEEDS]


def stages() -> dict[str, list[dict]]:
    s = {}
    # Q1a: framing x {0-shot, one demonstration per label} for each model (3 demonstration draws)
    s["framing"] = [job(TUNE, model=m, framing=f, k=k, choice_seed=c, order_seed=c)
                    for m in MODELS for f in FRAMINGS for k in (0, 1) for c in (SEEDS if k else (0,))]
    # Q1b: instruction wording, for the framings that have variants
    s["instruction"] = [job(TUNE, framing=f, system=i, k=k, choice_seed=c, order_seed=c)
                        for f in P.INSTRUCTIONS for i in range(len(P.INSTRUCTIONS[f])) for k in (0, 1)
                        for c in (SEEDS if k else (0,))]
    # Q1c: number of demonstrations (random sets) and choice by similarity (kNN)
    s["shots"] = [job(TUNE, framing=f, k=k, choice_seed=c, order_seed=c) for f in ("yesno", "letter", "word")
                  for k in (1, 2, 4, 8) for c in SEEDS] + \
                 [job(TUNE, framing=f, k=k, choice="knn") for f in ("yesno", "letter", "word") for k in (1, 2, 4)]
    # Q1d: order: the same three sets of one demonstration per label in all 6 orders
    s["order"] = [job(TUNE, framing=f, k=1, choice_seed=c, perm=o) for f in ("yesno", "letter")
                  for c in SEEDS for o in range(6)]
    # Q1e: decoding: free generation (greedy, sampling, majority vote of 5 samples) vs scored options
    s["decoding"] = [job(TUNE, framing=f, k=k, decoder=d, choice_seed=0, order_seed=0)
                     for f in ("yesno", "letter") for k in (0, 1) for d in SAMPLERS]
    s.update(final_stages())
    return s


# Q3: the prompting systems chosen on the tuning sample (analyse.py q1), one per model family worth
# keeping. Zero-shot systems are scored once on the whole pool (an item's prediction does not depend
# on the fold); few-shot systems draw their demonstrations from each fold's training part (a new
# draw per fold, so the CV spread includes the choice of demonstrations) and are scored on a fixed
# sample of FOLD_N items of each held-out fold.
FINAL = {
    "qwen0.5-0shot": dict(model="qwen2.5-0.5b", framing="word", system=2, k=0),
    "qwen1.5-0shot": dict(model="qwen2.5-1.5b", framing="letter", k=0),
    "olmo1-1shot": dict(model="olmo2-1b", framing="word", k=1),
}
FOLD_N = 5000
ROBUST = ("snli", "anli", "hans", "para-orig", "para-p-40", "para-p-80", "para-h-40", "para-h-80")
VALID = ("validation_matched", "validation_mismatched")


def final_stages() -> dict[str, list[dict]]:
    cv, held, rob = [], [], []
    for c in FINAL.values():
        if c["k"] == 0:
            cv.append(job({"name": "pool"}, **c))
            held += [job({"name": v}, **c) for v in VALID]
            rob += [job({"name": r}, **c) for r in ROBUST]
        else:
            cv += [job({"name": "fold", "seed": s, "fold": f, "n": FOLD_N}, **c, choice_seed=K * s + f, order_seed=K * s + f)
                   for s in SEEDS for f in range(K)]
            held += [job({"name": v}, **c, choice_seed=d, order_seed=d) for v in VALID for d in SEEDS]
            rob += [job({"name": r}, **c, choice_seed=0, order_seed=0) for r in ROBUST]
    # LoRA: the adapters of fold 0 (CV seeds 0-2), scored with the prompt they were trained on
    import lora
    ad = [(f"lora/{key(j)}", j["framing"]) for j in lora.stages()["lora-cv"] if j["split"]["fold"] == 0]
    lrob = [job({"name": v}, model=lora.BASE["model"], framing=fr, adapter=a) for a, fr in ad for v in VALID + ROBUST]
    # resources: every final system on the same 3,000 tuning pairs on one unshared A100 (the times
    # of the other runs come from a shared A40 and are not comparable)
    bench = [job({"name": "tune", "bench": "a100"}, **c) for c in FINAL.values()] + \
            [job({"name": "tune", "bench": "a100"}, model=lora.BASE["model"], framing=ad[0][1], adapter=ad[0][0])]
    # checks asked after the fact: (1) does the LoRA adapter gain from demonstrations in its prompt?
    # (2) do newer Qwen generations (Qwen3, Qwen3.5) change the Q1 picture? Tuning sample, our A40.
    fewshot = [job(TUNE, model=lora.BASE["model"], framing=ad[0][1], adapter=ad[0][0], k=k, choice_seed=c, order_seed=c)
               for k in (0, 1, 2) for c in (SEEDS if k else (0,))]
    newer = [job(TUNE, model=m, framing=f) for m in ("qwen3-0.6b", "qwen3-1.7b", "qwen3.5-0.8b", "qwen3.5-2b")
             for f in FRAMINGS]
    # blog post: the size-fold adapters, and the untrained model with the same prompt (0 pairs)
    sets = ("validation_matched", "hans", "anli")
    size = [job({"name": v}, model=lora.BASE["model"], framing=j["framing"], adapter=f"lora/{key(j)}")
            for j in lora.stages()["size-fold"] for v in sets] + \
           [job({"name": v}, model=lora.BASE["model"], framing=lora.BASE["framing"]) for v in sets]
    return {"final-cv": cv, "final-valid": held, "final-robust": rob, "lora-robust": lrob, "bench": bench,
            "check-lora-fewshot": fewshot, "check-newer": newer, "size-robust": size}


def canonical(j: dict) -> dict:
    return json.loads(json.dumps(j, sort_keys=True))


def key(j: dict) -> str:
    return hashlib.sha1(json.dumps(canonical(j), sort_keys=True).encode()).hexdigest()[:16]


class Data:
    def __init__(self):
        self.mnli = load_mnli()
        tr = self.mnli["train"]
        self.groups = tr.promptID.to_numpy()
        self.pool, self.tune = carve_tuning_set(self.groups)
        self.tune_sample = np.sort(np.random.default_rng(0).choice(self.tune, TUNE_N, replace=False))
        self.labels = tr.label.to_numpy()
        self.texts = (tr.premise + " " + tr.hypothesis).tolist()
        self._folds = {}

    def folds(self, seed):
        if seed not in self._folds:
            self._folds[seed] = grouped_kfold(self.groups[self.pool], K, seed)
        return self._folds[seed]

    def eval_set(self, split: dict):
        """(premises, hypotheses, labels, item ids, source pool for demonstrations)."""
        name, tr = split["name"], self.mnli["train"]
        if name in ("tune", "fold", "pool"):
            if name == "tune":
                idx, source = self.tune_sample, self.pool
            elif name == "pool":
                idx, source = self.pool, self.pool
            else:
                f = self.folds(split["seed"])[split["fold"]]
                idx, source = self.pool[f.val], self.pool[f.train]
                if "n" in split:        # a fixed sample of the held-out fold (the same for every system)
                    idx = np.sort(np.random.default_rng(1000 * split["seed"] + split["fold"]).choice(idx, split["n"], replace=False))
            return tr.premise.to_numpy()[idx], tr.hypothesis.to_numpy()[idx], self.labels[idx], idx, source
        df = self.mnli[name] if name in self.mnli else extra_set(name)
        return df.premise.to_numpy(), df.hypothesis.to_numpy(), df.label.to_numpy(), np.arange(len(df)), self.pool


def extra_set(name):
    import robust
    return robust.load(name)


def demonstrations(j: dict, data: Data, prem, hyp, source):
    """One list of (premise, hypothesis, label) per item."""
    tr = data.mnli["train"]
    as_demo = lambda i: (tr.premise[i], tr.hypothesis[i], int(data.labels[i]))
    if j["k"] == 0:
        return [()] * len(prem)
    if j["choice"] == "random":
        d = [as_demo(i) for i in D.random_set(data.labels, source, j["k"], j["choice_seed"], j["order_seed"], j["perm"])]
        return [d] * len(prem)
    sets = D.knn_sets(data.texts, data.labels, source, [p + " " + h for p, h in zip(prem, hyp)], j["k"])
    return [[as_demo(i) for i in row] for row in sets]


def run_job(j: dict, lm: LM, data: Data) -> tuple[dict, dict]:
    prem, hyp, y, idx, source = data.eval_set(j["split"])
    t0 = time.time()
    ds = demonstrations(j, data, prem, hyp, source)
    system = P.INSTRUCTIONS[j["framing"]][j["system"]] if j["system"] else None
    msgs = [P.messages(j["framing"], p, h, d, system) for p, h, d in zip(prem, hyp, ds)]
    answers = list(P.FRAMINGS[j["framing"]]["answers"])
    dec = j["decoder"]
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    out = {"idx": idx.astype(np.int32)}
    m = {}
    if dec["kind"] == "score":
        lp = lm.score(msgs, answers).numpy()
        pred = lp.argmax(1)
        mass = np.exp(lp).sum(1)
        norm = lp - np.logaddexp.reduce(lp, 1, keepdims=True)       # renormalised over the three options
        out["logp"] = lp.astype(np.float32)
        m.update(mass_median=float(np.median(mass)), mass_mean=float(mass.mean()))
        if j["split"]["name"] != "hans":
            m.update(nll=float(-norm[np.arange(len(y)), y].mean()), ece=ece(np.exp(norm), y))
    else:
        n = dec.get("n", 1)
        votes = []
        for r in range(n):
            texts = lm.generate(msgs, max_new_tokens=10, temperature=dec.get("T", 0.0), top_p=dec.get("top_p", 1.0),
                                seed=dec.get("seed", 0) * 100 + r)
            votes.append([P.parse(j["framing"], t) for t in texts])
            if r == 0:
                out["text"] = np.array(texts[:200])
        votes = np.array(votes)                                      # (n, items)
        counts = np.stack([(votes == c).sum(0) for c in range(3)], 1)
        pred = np.where(counts.max(1) > 0, counts.argmax(1), -1)    # ties go to the lower label index
        out["votes"] = votes.astype(np.int8)
        m.update(invalid=float((pred == -1).mean()))
    out["pred"] = pred.astype(np.int8)
    if j["split"]["name"] == "hans":       # two labels: entailment vs non-entailment (neutral or contradiction)
        hit = (pred == 0) == (y == 0)
        m.update(accuracy=float(hit.mean()), acc_entailed=float(hit[y == 0].mean()), acc_non_entailed=float(hit[y == 1].mean()))
    else:
        m.update(accuracy=float((pred == y).mean()), macro_f1=float(f1_score(y, pred, labels=[0, 1, 2], average="macro")))
    m.update(
             pred_dist=np.bincount(pred + 1, minlength=4)[1:].tolist(), n=int(len(y)),
             seconds=round(time.time() - t1, 1), seconds_demos=round(t1 - t0, 1),
             peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
             prompt_tokens_mean=float(np.mean([len(lm.prompt_ids(x)) for x in msgs[:200]])),
             host=socket.gethostname(), gpu=torch.cuda.get_device_name(0))
    return m, out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            err += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    return float(err)


def claim(lock: Path) -> bool:
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
            os.close(fd)
            return True
        except FileExistsError:
            host, pid = lock.read_text().split()
            if host == socket.gethostname() and not Path(f"/proc/{pid}").exists():
                lock.unlink(missing_ok=True)
                continue
            return False
    return False


def main(names: list[str]):
    all_stages = stages()
    jobs = [j for n in names for j in all_stages[n]]
    (RESULTS / "fits").mkdir(parents=True, exist_ok=True)
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    (RESULTS / "locks").mkdir(parents=True, exist_ok=True)
    jobs.sort(key=lambda j: (j["model"], str(j["adapter"])))       # load each model once
    data, lm, loaded = None, None, None
    for j in jobs:
        k = key(j)
        if (RESULTS / "fits" / f"{k}.json").exists() or not claim(RESULTS / "locks" / k):
            continue
        try:
            data = data or Data()
            if loaded != (j["model"], j["adapter"]):
                del lm
                torch.cuda.empty_cache()
                lm, loaded = LM(j["model"], j["adapter"]), (j["model"], j["adapter"])
            m, out = run_job(j, lm, data)
            torch.cuda.empty_cache()        # give back the cached memory: the GPU is shared with other workers
            np.savez_compressed(RESULTS / "preds" / f"{k}.npz", **out)
            (RESULTS / "fits" / f"{k}.json").write_text(json.dumps(dict(job=canonical(j), **m)))
            print(k, json.dumps({x: m[x] for x in ("accuracy", "seconds")}), j["model"], j["framing"], j["k"],
                  j["choice"], j["decoder"], flush=True)
        except Exception as e:          # one failing job must not stop the worker; it is retried on the next run
            import traceback
            traceback.print_exc()
            print("FAILED", k, json.dumps(canonical(j)), repr(e), flush=True)
            torch.cuda.empty_cache()
        finally:
            (RESULTS / "locks" / k).unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1:])
