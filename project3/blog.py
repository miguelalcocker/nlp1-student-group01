"""Numbers for the blog post. Usage: python blog.py section [section ...]

  overlap   MNLI training pairs: how often the label is entailment as a function of how many of the
            hypothesis's words occur in the premise (the cue HANS tests; our P1 model used it as a feature)
  hans      HANS non-entailed items: accuracy and confidence of each system, per heuristic
  examples  HANS items where the LoRA adapters (all 3 seeds) answer "entailment" with high confidence
  size      MNLI-m, HANS and ANLI against the number of LoRA training pairs (stage size-robust)
Outputs: results/blog_<section>.txt (and .json for the figures).
"""
import json
import re
import sys

import numpy as np
import pandas as pd

import analyse
import run

R = run.RESULTS
WORD = re.compile(r"[a-z0-9']+")
SYSTEMS = {"p2 rnn": "P2 BiLSTM", "qwen1.5-0shot": "Qwen 1.5B, 0-shot", "olmo1-1shot": "OLMo-2 1B, 1-shot",
           "qwen0.5-0shot": "Qwen 0.5B, 0-shot", "lora": "Qwen 0.5B + LoRA"}


def overlap_frac(prem, hyp):
    out = np.empty(len(prem))
    for i, (p, h) in enumerate(zip(prem, hyp)):
        pw, hw = set(WORD.findall(p.lower())), WORD.findall(h.lower())
        out[i] = np.mean([w in pw for w in hw]) if hw else 0.0
    return out


def overlap(lines):
    from llm.data import load_mnli
    tr = load_mnli()["train"]
    f = overlap_frac(tr.premise.to_numpy(), tr.hypothesis.to_numpy())
    y = tr.label.to_numpy()
    bins = [0, .2, .4, .6, .8, .999, 1.0001]
    names = ["0-20%", "20-40%", "40-60%", "60-80%", "80-<100%", "100%"]
    b = np.digitize(f, bins[1:-1], right=False)
    rows = []
    for k, n in enumerate(names):
        m = b == k
        d = np.bincount(y[m], minlength=3) / m.sum()
        rows.append(dict(bin=n, n=int(m.sum()), share=float(m.mean()), entailment=d[0], neutral=d[1], contradiction=d[2]))
    df = pd.DataFrame(rows)
    lines.append(f"MNLI train, {len(y)} pairs; overlap = share of hypothesis words found in the premise")
    lines.append(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    full = f >= 0.999
    lines.append(f"all hypothesis words in premise: {full.mean():.1%} of pairs, of which entailment {np.mean(y[full] == 0):.1%}"
                 f" (all pairs: {np.mean(y == 0):.1%})")
    (R / "blog_overlap.json").write_text(df.to_json(orient="records"))


def hans_sets():
    import robust
    d = robust.load("hans")
    return d, d.label.to_numpy()


def p_ent(l):
    return np.exp(l[:, 0] - np.logaddexp.reduce(l, 1))


def hans(lines):
    d, y = hans_sets()
    lp = analyse.set_logp()
    rows = []
    for s, name in SYSTEMS.items():
        runs = lp[(s, "hans")]
        for h in ("lexical_overlap", "subsequence", "constituent"):
            m = (d.heuristic.to_numpy() == h) & (y == 1)
            pe = np.stack([p_ent(l)[m] for l in runs])           # (runs, items)
            wrong = np.stack([l[m].argmax(1) == 0 for l in runs])  # as in Q4: the predicted option is entailment
            conf_wrong = np.where(wrong, pe, np.nan)
            rows.append(dict(system=name, heuristic=h, acc=100 * (1 - wrong.mean()),
                             conf_when_wrong=100 * np.nanmean(conf_wrong),
                             wrong_over_90=100 * (pe > 0.9).mean(), runs=len(runs)))
    df = pd.DataFrame(rows)
    lines.append("HANS non-entailed items (5k per heuristic): accuracy %, mean P(entailment) when it answers entailment %, "
                 "% of items with P(entailment) > 90%; mean over runs")
    lines.append(df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    (R / "blog_hans.json").write_text(df.to_json(orient="records"))


def examples(lines):
    d, y = hans_sets()
    lp = analyse.set_logp()
    lora = np.stack([p_ent(l) for l in lp[("lora", "hans")]])
    q15 = p_ent(lp[("qwen1.5-0shot", "hans")][0])
    rnn = np.stack([p_ent(l) for l in lp[("p2 rnn", "hans")]])
    out = []
    for h in ("lexical_overlap", "subsequence", "constituent"):
        m = np.flatnonzero((d.heuristic.to_numpy() == h) & (y == 1) & (lora.min(0) > 0.95))
        lines.append(f"{h}: {len(m)} non-entailed items with P(ent) > 95% for all 3 LoRA seeds")
        rng = np.random.default_rng(0)
        for i in rng.choice(m, min(6, len(m)), replace=False):
            r = d.iloc[i]
            e = dict(heuristic=h, subcase=r.subcase, premise=r.premise, hypothesis=r.hypothesis,
                     lora=float(lora[:, i].mean()), qwen15=float(q15[i]), p2_rnn=float(rnn[:, i].mean()))
            out.append(e)
            lines.append(f"  [{r.subcase}] P: {r.premise} | H: {r.hypothesis} | LoRA {e['lora']:.3f}"
                         f" Qwen1.5B {e['qwen15']:.3f} BiLSTM {e['p2_rnn']:.3f}")
    (R / "blog_examples.json").write_text(json.dumps(out, indent=1))


def size(lines):
    import lora as L
    df = analyse.fits()
    d, y = hans_sets()
    heur = d.heuristic.to_numpy()
    jobs = {f"lora/{run.key(j)}": (j["n_train"], j["seed"]) for j in L.stages()["size-fold"]}
    jobs |= {f"lora/{run.key(j)}": (282552, j["seed"]) for j in L.stages()["lora-cv"] if j["split"]["fold"] == 0}
    rows = []
    for _, r in df.iterrows():
        sp = json.loads(r.split)
        if "bench" in sp or sp["name"] not in ("validation_matched", "hans", "anli") or r.model != L.BASE["model"]:
            continue
        if isinstance(r.adapter, str) and r.adapter in jobs:
            n, seed = jobs[r.adapter]
        elif not isinstance(r.adapter, str) and r.framing == L.BASE["framing"] and r.k == 0 and r.system == 0:
            n, seed = 0, 0
        else:
            continue
        lp = np.load(R / "preds" / f"{r.key}.npz")["logp"]
        row = dict(n_train=n, seed=seed, set=sp["name"])
        if sp["name"] == "hans":
            pe = p_ent(lp)
            hit = (lp.argmax(1) == 0) == (y == 0)
            row.update(acc=100 * hit.mean(), ent=100 * hit[y == 0].mean(), non=100 * hit[y == 1].mean(),
                       **{f"non_{h[:4]}": 100 * hit[(y == 1) & (heur == h)].mean() for h in ("lexical_overlap", "subsequence", "constituent")},
                       conf_wrong_non=100 * pe[(y == 1) & (pe > 0.5)].mean())
        else:
            row.update(acc=100 * r.accuracy)
        rows.append(row)
    t = pd.DataFrame(rows)
    (R / "blog_size.json").write_text(t.to_json(orient="records"))
    g = t.groupby(["set", "n_train"]).agg(["mean", "std", "count"]).drop(columns="seed")
    lines.append(g.to_string(float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    for sec in sys.argv[1:]:
        lines = []
        globals()[sec](lines)
        txt = "\n".join(lines)
        (R / f"blog_{sec}.txt").write_text(txt + "\n")
        print(f"== {sec}\n{txt}")
