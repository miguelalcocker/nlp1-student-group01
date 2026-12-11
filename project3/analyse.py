"""Tables for the slides. Usage: python analyse.py [section ...]   (sections: q1 q2)

Every number is a mean over demonstration draws or training seeds (3), with their SD; the tuning
sample has 3,000 pairs, so an accuracy has a sampling SE of about 0.9 pp, and a difference
between two settings scored on the same items a smaller one (reported as `se_pair`, from the
per-item differences, averaged over seeds).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run

R = run.RESULTS


def fits(kind="fits") -> pd.DataFrame:
    rows = []
    for p in (R / kind).glob("*.json"):
        r = json.loads(p.read_text())
        j = r.pop("job")
        r.pop("curve", None)
        # the job's settings win over metrics of the same name (n_train: requested vs drawn)
        rows.append({**{f"{k}_actual" if k in j else k: v for k, v in r.items()},
                     **{k: (json.dumps(v, sort_keys=True) if isinstance(v, dict) else v) for k, v in j.items()}, "key": p.stem})
    return pd.DataFrame(rows)


def preds(key: str) -> np.ndarray:
    return np.load(R / "preds" / f"{key}.npz")["pred"]


def summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, dropna=False)
    return g.agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), n_runs=("accuracy", "size"),
                 nll=("nll", "mean") if "nll" in df else ("accuracy", "size"),
                 sec=("seconds", "mean")).assign(acc=lambda d: 100 * d.acc, sd=lambda d: 100 * d.sd).round(2)


def q1():
    df = fits()
    df = df[(df.split == json.dumps({"name": "tune"})) & df.adapter.isna()]     # not the A100 bench runs
    df["decoder_kind"] = df.decoder.map(lambda d: json.loads(d)["kind"])
    pd.set_option("display.width", 200, "display.max_rows", 500)
    sc = df[df.decoder_kind == "score"]
    print("== framing x shots x model (scored options, random demonstrations)")
    print(summary(sc[(sc.choice == "random") & sc.perm.isna() & (sc.system == 0) & (sc.k <= 1)],
                  ["model", "framing", "k"]).to_string())
    print("\n== instruction wording (qwen2.5-0.5b)")
    print(summary(sc[(sc.model == "qwen2.5-0.5b") & sc.perm.isna() & (sc.k <= 1) & (sc.choice == "random")],
                  ["framing", "system", "k"]).to_string())
    print("\n== number and choice of demonstrations (qwen2.5-0.5b, system 0)")
    print(summary(sc[(sc.model == "qwen2.5-0.5b") & sc.perm.isna() & (sc.system == 0)], ["framing", "choice", "k"]).to_string())
    print("\n== order: one demonstration per label, 3 sets x 6 orders")
    o = sc[sc.perm.notna()]
    if len(o):
        o = o.assign(acc100=100 * o.accuracy)
        t = o.groupby(["framing", "choice_seed"]).acc100.agg(["mean", "std", "min", "max"]).round(2)
        print(t.to_string())
        print("spread across sets of the mean over orders:",
              o.groupby(["framing", "choice_seed"]).acc100.mean().groupby("framing").std().round(2).to_dict())
    print("\n== decoding")
    d = df[(df.model == "qwen2.5-0.5b") & (df.system == 0) & df.perm.isna() & (df.k <= 1) & (df.choice_seed == 0) & (df.choice == "random")]
    d = d.assign(dec=d.decoder.map(lambda x: json.dumps({k: v for k, v in json.loads(x).items() if k != "seed"})))
    print(d.groupby(["framing", "k", "dec"]).agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), n=("accuracy", "size"),
                                                invalid=("invalid", "mean")).assign(acc=lambda x: 100 * x.acc, sd=lambda x: 100 * x.sd)
          .round(2).to_string())


def q2():
    df = fits("lora")
    base = {k: v for k, v in __import__("lora").BASE.items() if k != "seed"}
    df["change"] = df.apply(lambda r: ", ".join(f"{k}={r[k]}" for k in base if r[k] != base[k]) or "base", axis=1)
    print(df.groupby("change").agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), n=("accuracy", "size"),
                                   train_s=("train_seconds", "mean"), ex_s=("train_examples_per_s", "mean"),
                                   gb=("peak_train_gb", "mean"), params=("n_trainable", "first"))
          .assign(acc=lambda x: 100 * x.acc, sd=lambda x: 100 * x.sd).sort_values("acc").round(2).to_string())


def fold_scores(sample: bool = False) -> dict[str, np.ndarray]:
    """Accuracy on each of the 15 held-out folds (ordered by CV seed, fold) for every final system.
    Zero-shot systems are read off their single run on the pool; the few-shot system was scored on a
    fixed sample of FOLD_N items of each fold, so it is always scored on that sample. With
    sample=True every system is scored on those same items (item-paired comparisons)."""
    data = run.Data()
    n_train = len(data.labels)
    df = fits()

    def collect(keys) -> np.ndarray:
        pred = np.full(n_train, -1, dtype=np.int8)
        for k in keys:
            pr = np.load(R / "preds" / f"{k}.npz")
            pred[pr["idx"]] = pr["logp"].argmax(1)
        return pred

    preds, sampled = {}, {}
    for name, c in run.FINAL.items():
        rows = df[(df.model == c["model"]) & (df.framing == c["framing"]) & (df.k == c["k"])
                  & (df.system == c.get("system", 0)) & df.adapter.isna()]
        split = rows.split.map(json.loads)
        keys = rows[split.map(lambda d: d["name"] == ("pool" if c["k"] == 0 else "fold"))].key
        preds[name], sampled[name] = collect(keys), c["k"] > 0
    lo = fits("lora")
    lo = lo[lo.split.str.contains('"fold"')]
    seeds = lo.split.map(lambda d: json.loads(d)["seed"])
    lora_preds = {s: collect(lo[seeds == s].key) for s in run.SEEDS}    # folds of one seed partition the pool
    scores = {name: [] for name in [*preds, "lora"]}
    for s in run.SEEDS:
        for f in range(run.K):
            full = data.pool[data.folds(s)[f].val]
            sub = np.sort(np.random.default_rng(1000 * s + f).choice(full, run.FOLD_N, replace=False))
            for name, p in [*preds.items(), ("lora", lora_preds[s])]:
                idx = sub if (sample or sampled.get(name)) else full
                if (p[idx] >= 0).all():
                    scores[name].append(float((p[idx] == data.labels[idx]).mean()))
    base = json.loads((R / "baselines.json").read_text())
    if not sample:      # projects 1 and 2: full folds only
        scores.update({k: v for k, v in base.items() if k in ("p1 overlap siamese", "p2 rnn", "p2 pool")})
    return {k: np.array(v) for k, v in scores.items() if len(v) == 15}


def q3():
    from llm.stats import posterior, regions
    sc = fold_scores()
    print("== 15 held-out folds (premise-grouped 5-fold CV x 3 seeds; the folds of projects 1 and 2)")
    for k, v in sorted(sc.items(), key=lambda kv: kv[1].mean()):
        print(f"{k:22s} {100 * v.mean():6.2f}  sd {100 * v.std(ddof=1):4.2f}  [{100 * v.min():.2f}, {100 * v.max():.2f}]")
    names = sorted(sc, key=lambda k: sc[k].mean())
    print("\n== correlated t-test, ROPE 1 pp: mean diff (B - A), 95% interval, P(A wins), P(tie), P(B wins)")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            t = posterior(sc[a], sc[b])
            lo, hi = t.ppf([0.025, 0.975])
            pa, tie, pb = regions(t)
            print(f"{a:20s} vs {b:20s} {100 * t.mean():6.2f} [{100 * lo:6.2f}, {100 * hi:6.2f}]  {pa:.3f} {tie:.3f} {pb:.3f}")


P2_ROBUST = Path("/tmp/nlp2/results/robust")       # robust_p2.py's outputs (logp per item)


def set_logp() -> dict[tuple[str, str], list[np.ndarray]]:
    """(system, set) -> option log-probabilities per run (3 runs: demonstration draws are not
    repeated on these sets, so for LLM prompts it is one run; LoRA and P2: fold-0 models of the
    3 CV seeds)."""
    df = fits()
    out = {}
    for name, c in run.FINAL.items():
        rows = df[(df.model == c["model"]) & (df.framing == c["framing"]) & (df.k == c["k"])
                  & (df.system == c.get("system", 0)) & df.adapter.isna()]
        for _, r in rows.iterrows():
            sp = json.loads(r.split)
            if sp["name"] in run.VALID + run.ROBUST and "bench" not in sp:
                out.setdefault((name, sp["name"]), []).append(np.load(R / "preds" / f"{r.key}.npz")["logp"])
    final = {f"lora/{run.key(j)}" for j in __import__("lora").stages()["lora-cv"] if j["split"]["fold"] == 0}
    for _, r in df[df.adapter.isin(final)].iterrows():     # the final adapters (not the size-fold ones)
        sp = json.loads(r.split)
        if "bench" not in sp:
            out.setdefault(("lora", sp["name"]), []).append(np.load(R / "preds" / f"{r.key}.npz")["logp"])
    for f in sorted(P2_ROBUST.glob("*_s*_*.npz")):
        sysname, rest = f.stem.split("_s", 1)
        if sysname in ("rnn", "pool"):
            out.setdefault((f"p2 {sysname}", rest.split("_", 1)[1]), []).append(np.load(f)["logp"])
    return out


def q4():
    import robust
    lp = set_logp()
    systems = ["p2 pool", "p2 rnn", *run.FINAL, "lora"]
    sets = {n: robust.load(n) if n not in run.VALID else None for n in run.ROBUST + run.VALID}
    mn = __import__("llm.data", fromlist=["load_mnli"]).load_mnli()
    for v in run.VALID:
        sets[v] = mn[v]
    rows = []
    for sysn in systems:
        row = {"system": sysn}
        for n, d in sets.items():
            if n.startswith("para-"):
                continue
            runs = lp.get((sysn, n), [])
            if not runs:
                continue
            y = d.label.to_numpy()
            accs = []
            for l in runs:
                pred = l.argmax(1)
                hit = (pred == 0) == (y == 0) if n == "hans" else pred == y
                accs.append(hit.mean())
                if n == "anli":
                    for rd in (1, 2, 3):
                        row.setdefault(f"anli r{rd}", []).append(hit[d["round"].to_numpy() == rd].mean())
                if n == "hans":
                    for h in ("lexical_overlap", "subsequence", "constituent"):
                        for lab, ln in ((0, "ent"), (1, "non")):
                            m = (d.heuristic.to_numpy() == h) & (y == lab)
                            row.setdefault(f"hans {h[:4]} {ln}", []).append(hit[m].mean())
            row[n] = accs
        rows.append(row)
    t = pd.DataFrame([{k: (100 * np.mean(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]).set_index("system")
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print("== accuracy % (mean over runs). HANS: entailment vs not")
    print(t.round(1).T.to_string())
    # paraphrases: same items, original vs paraphrase, on the faithful ones (mutual entailment)
    para = pd.read_json(robust.DATA / "paraphrases.jsonl", lines=True)
    print("\n== paraphrase robustness on faithful paraphrases: acc orig -> para (pp change, SE), % predictions flipped")
    for side in ("p", "h"):
        for lex in robust.LEX:
            ok = para[f"{side}{lex}_mutual"].to_numpy()
            y = para.label.to_numpy()
            line = [f"{side}{lex} (n={ok.sum()})"]
            for sysn in systems:
                o, q = lp.get((sysn, "para-orig")), lp.get((sysn, f"para-{side}-{lex}"))
                if not o or not q:
                    continue
                d, fl, ao = [], [], []
                for a, b in zip(o, q):
                    pa, pb = a.argmax(1)[ok], b.argmax(1)[ok]
                    d.append((pb == y[ok]).astype(float) - (pa == y[ok]))
                    fl.append((pa != pb).mean())
                    ao.append((pa == y[ok]).mean())
                dm = np.mean(d, 0)
                line.append(f"{sysn}: {100 * np.mean(ao):.1f}{100 * dm.mean():+.1f} (±{100 * dm.std(ddof=1) / np.sqrt(len(dm)):.1f}) flip {100 * np.mean(fl):.1f}")
            print("  " + " | ".join(line))


def tune_logp() -> dict[str, np.ndarray]:
    """Option log-probabilities on the 3,000 tuning pairs, per system (for fitting a temperature):
    the Q1 run of each prompt (demonstration draw 0, as on the robustness sets) and the A100 bench
    run of the LoRA adapter of fold 0, CV seed 0."""
    df = fits()
    out = {}
    tune = df.split == json.dumps({"name": "tune"})
    for name, c in run.FINAL.items():
        r = df[tune & (df.model == c["model"]) & (df.framing == c["framing"]) & (df.k == c["k"])
               & (df.system == c.get("system", 0)) & df.adapter.isna() & (df.choice_seed == 0)
               & (df.decoder == json.dumps({"kind": "score"})) & (df.choice == "random") & df.perm.isna()]
        out[name] = np.load(R / "preds" / f"{r.key.iloc[0]}.npz")["logp"]
    r = df[df.adapter.notna() & df.split.str.contains("bench")]
    out["lora"] = np.load(R / "preds" / f"{r.key.iloc[0]}.npz")["logp"]
    return out


def normalise(lp, T=1.0):
    z = lp / T
    return np.exp(z - np.logaddexp.reduce(z, 1, keepdims=True))


def fit_temperature(lp, y) -> float:
    from scipy.optimize import minimize_scalar
    nll = lambda logT: -np.log(normalise(lp, np.exp(logT))[np.arange(len(y)), y] + 1e-12).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def risk_coverage(p, y):
    """Accuracy of the most confident fraction c of the items, for c in COVER; and AURC (area under
    the risk-coverage curve, lower is better)."""
    conf, hit = p.max(1), p.argmax(1) == y
    o = np.argsort(-conf, kind="stable")
    cum = np.cumsum(hit[o]) / np.arange(1, len(y) + 1)
    at = {c: float(cum[int(c * len(y)) - 1]) for c in (0.5, 0.8, 1.0)}
    return at, float(np.mean(1 - cum))


def q5():
    lp = set_logp()
    tl = tune_logp()
    data = run.Data()
    y_tune = data.labels[data.tune_sample]
    mn = __import__("llm.data", fromlist=["load_mnli"]).load_mnli()
    import robust
    ys = {"validation_matched": mn["validation_matched"].label.to_numpy(), "snli": robust.load("snli").label.to_numpy(),
          "anli": robust.load("anli").label.to_numpy()}
    temps = {k: fit_temperature(v, y_tune) for k, v in tl.items()}
    print("== temperature fitted on the tuning sample:", {k: round(v, 2) for k, v in temps.items()})
    print("== per set: acc | ECE raw -> scaled | NLL raw -> scaled | acc of most confident 50% / 80% | AURC")
    for sysn in ["p2 pool", "p2 rnn", *run.FINAL, "lora"]:
        for n, y in ys.items():
            runs = lp.get((sysn, n))
            if not runs:
                continue
            res = []
            for l in runs:
                p = normalise(l) if sysn.startswith(("p2",)) is False else np.exp(l - np.logaddexp.reduce(l, 1, keepdims=True))
                q = normalise(l, temps.get(sysn, 1.0))
                at, aurc = risk_coverage(p, y)
                res.append([(p.argmax(1) == y).mean(), run.ece(p, y), run.ece(q, y),
                            -np.log(p[np.arange(len(y)), y] + 1e-12).mean(), -np.log(q[np.arange(len(y)), y] + 1e-12).mean(),
                            at[0.5], at[0.8], aurc])
            m = np.mean(res, 0)
            print(f"{sysn:15s} {n:19s} acc {100 * m[0]:5.1f} | ECE {100 * m[1]:5.1f} -> {100 * m[2]:5.1f} | NLL {m[3]:.3f} -> {m[4]:.3f}"
                  f" | top50% {100 * m[5]:5.1f} top80% {100 * m[6]:5.1f} | AURC {100 * m[7]:5.1f}")
    print("\n== agreement of LoRA and Qwen 1.5B 0-shot as a signal (first run of each)")
    for n, y in ys.items():
        la, lb = lp[("lora", n)][0], lp[("qwen1.5-0shot", n)][0]
        a, b = la.argmax(1), lb.argmax(1)
        ag = a == b
        conf = normalise(la).max(1)
        top = np.argsort(-conf, kind="stable")[:ag.sum()]
        print(f"{n:19s} agree {100 * ag.mean():5.1f}% | LoRA acc: all {100 * (a == y).mean():5.1f}, on agreed {100 * (a[ag] == y[ag]).mean():5.1f}, "
              f"on as many most-confident {100 * (a[top] == y[top]).mean():5.1f} | disagreed: LoRA {100 * (a[~ag] == y[~ag]).mean():5.1f}, "
              f"Qwen {100 * (b[~ag] == y[~ag]).mean():5.1f}")


def checks():
    """Checks asked for after the main runs (tuning sample, our A40)."""
    df = fits()
    df = df[df.split == json.dumps({"name": "tune"})]
    lo = df[df.adapter.notna()].assign(acc=lambda d: 100 * d.accuracy)
    print("== LoRA adapter (fold 0, CV seed 0) with demonstrations in its prompt (yes/maybe/no; 3 draws)")
    print(lo.groupby("k").agg(acc=("acc", "mean"), sd=("acc", "std"), n=("acc", "size"), sec=("seconds", "mean")).round(2).to_string())
    nw = df[df.model.str.startswith(("qwen3", "qwen2.5")) & df.adapter.isna() & (df.k == 0) & (df.system == 0)
            & (df.decoder == json.dumps({"kind": "score"}))]
    print("\n== Qwen generations, 0-shot, scored options, default instruction (Qwen3/3.5 with thinking off)")
    print((100 * nw.pivot_table(index="model", columns="framing", values="accuracy")).round(1).to_string())


if __name__ == "__main__":
    for s in sys.argv[1:] or ["q1", "q2"]:
        globals()[s]()
