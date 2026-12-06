"""Project 2's final systems on project 3's robustness sets (run from project 2's directory).

Usage: python robust_p2.py train            (fold 0 of CV seeds 0-2, as in run.py; saves weights)
       python robust_p2.py eval DIR3 SET...  (predict a robustness set built by project 3's robust.py)

P2 kept no model weights, so the BiLSTM and embed-and-pool systems (pretrained and scratch tables)
are retrained exactly as their CV fits of fold 0 (same job, same seed). Words of a new set are
mapped with the MultiNLI vocabulary of each system: a type MultiNLI never contained is <unk>, as it
would be for the deployed model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run
from nli import inputs
from nli.data import carve_tuning_set, grouped_kfold, load_mnli
from nli.text import map_to_rows, pad_ids, tokenise
from nli.train import PairTensors, fit, predict_log_probs

SYSTEMS = ("rnn", "rnn-random", "pool", "pool-random")
OUT = run.RESULTS / "robust"


def to_id_fn(c, data, pool):
    """The token -> id map that inputs.build used for this system's input choice."""
    case = inputs.resolve_case(c["emb"], c["case"])
    toks = inputs.tokens(c["tok"], data, run.CACHE)
    if c["emb"] == "random":
        tr = toks["train"]
        counts = {}
        for lst in ([tr["prem"][i] for i in np.unique(tr["pair_prem"][pool])], [tr["hyp"][i] for i in pool]):
            for x in lst:
                for t in x:
                    counts[t.lower()] = counts.get(t.lower(), 0) + 1
        vocab = sorted(t for t, n in counts.items() if n >= 2)
        type_id = {t: i + 2 for i, t in enumerate(vocab)}
        return lambda t: type_id.get(t.lower(), inputs.UNK)
    tab = inputs.table(c["emb"], data, run.CACHE)
    rows = map_to_rows(inputs.all_types(toks), tab.index, case)
    used = sorted(set(rows.values()))
    row_id = {r: i + 2 for i, r in enumerate(used)}
    type_id = {t: row_id[r] for t, r in rows.items()}
    return lambda t: type_id.get(t, inputs.UNK)


def tensors(df: pd.DataFrame, c, to_id, device) -> PairTensors:
    prem = [[to_id(t) for t in x] for x in tokenise(list(df.premise), None, c["tok"])]
    hyp = [[to_id(t) for t in x] for x in tokenise(list(df.hypothesis), None, c["tok"])]
    p, pl = pad_ids(prem, inputs.MAX_LEN)
    h, hl = pad_ids(hyp, inputs.MAX_LEN)
    shared = [sorted((set(a) & set(b)) - {inputs.PAD, inputs.UNK}) for a, b in zip(prem, hyp)]
    s, _ = pad_ids(shared)
    ids = lambda a: torch.as_tensor(np.asarray(a, dtype=np.int32), device=device)
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.int64), device=device)
    return PairTensors(ids(p), t(pl), t(np.arange(len(df))), ids(h), t(hl), ids(s), t(df.label.to_numpy()))


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_mnli()
    groups = data["train"].promptID.to_numpy()
    pool, tune_idx = carve_tuning_set(groups)
    ins = run.Inputs(data, pool, tune_idx, "cuda")
    for name in SYSTEMS:
        for seed in run.SEEDS:
            path = OUT / f"{name}_s{seed}.pt"
            if path.exists():
                continue
            c = run.MAIN[name]
            job = next(j for j in run.cv(c) if j["seed"] == seed and j["fold"] == 0)
            splits, meta = ins.get(c)
            tr = splits["train"]
            fold = grouped_kfold(groups[pool], run.K, seed)[0]
            tr_idx, val_idx = pool[fold.train], pool[fold.val]
            model = run.build_model(c, meta, seed).to("cuda")
            fit(model, tr, tr_idx, run.subset(tr, tune_idx), None, None, seed, c["lr"], c["weight_decay"],
                c["batch_size"], c["max_epochs"], c["patience"])
            lp = predict_log_probs(model, tr, val_idx)
            acc = float((lp.argmax(1) == tr.y.cpu().numpy()[val_idx]).mean())
            # the CV fit of the same job, to check that the retrained model is the same system
            ref = run.RESULTS / "fits" / f"{run.key(job)}.json"
            cv_acc = json.loads(ref.read_text())["accuracy"] if ref.exists() else None
            print(name, seed, "fold-0 accuracy", round(acc, 4), "CV fit", cv_acc, flush=True)
            torch.save(model.state_dict(), path)


def evaluate(dir3: str, names: list[str]):
    sys.path.insert(0, dir3)
    import robust        # project 3's loaders
    import os
    cwd = os.getcwd()
    data = load_mnli()
    groups = data["train"].promptID.to_numpy()
    pool, tune_idx = carve_tuning_set(groups)
    ins = run.Inputs(data, pool, tune_idx, "cuda")
    for set_name in names:
        os.chdir(dir3)
        df = robust.load(set_name) if set_name not in data else data[set_name]
        os.chdir(cwd)
        for name in SYSTEMS:
            c = run.MAIN[name]
            _, meta = ins.get(c)
            to_id = to_id_fn(c, data, pool)
            pt = tensors(df, c, to_id, "cuda")
            for seed in run.SEEDS:
                out = OUT / f"{name}_s{seed}_{set_name}.npz"
                if out.exists():
                    continue
                model = run.build_model(c, meta, seed).to("cuda")
                model.load_state_dict(torch.load(OUT / f"{name}_s{seed}.pt"))
                lp = predict_log_probs(model, pt, np.arange(len(df)))
                np.savez_compressed(out, logp=lp)
                y = df.label.to_numpy()
                acc = ((lp.argmax(1) == 0) == (y == 0)).mean() if set_name == "hans" else (lp.argmax(1) == y).mean()
                print(set_name, name, seed, "accuracy", round(float(acc), 4), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        evaluate(sys.argv[2], sys.argv[3:])
