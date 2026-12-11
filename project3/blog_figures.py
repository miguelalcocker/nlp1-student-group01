"""Figures for the blog post (web: about 800 px wide). Usage: python blog_figures.py [name ...]

Needs results/blog_*.json (python blog.py overlap hans size) and the per-item predictions.
Writes results/figures/blog_<name>.png.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyse as A
import blog
import run
from figures import BLUE, COLOR, GREY, INK, MUTED, NAME, ORANGE, RED

OUT = run.RESULTS / "figures"
R = run.RESULTS
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8.5, "lines.markersize": 5})
ORDER = ["p2 pool", "p2 rnn", "qwen0.5-0shot", "olmo1-1shot", "qwen1.5-0shot", "lora"]
LAB = ["entailment", "neutral", "contradiction"]
LCOL = ["#1baf7a", "#c9c8c3", RED]


def save(fig, name):
    fig.savefig(OUT / f"blog_{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", name)


def card():
    """Three HANS pairs that are NOT entailed, and each system's P(entailment)."""
    d, y = blog.hans_sets()
    lp = A.set_logp()
    picks = [("The judges were thanked by the student.", "The judges thanked the student.", "lexical overlap: same words"),
             ("The authors who contacted the lawyers avoided the banker.", "The lawyers avoided the banker.",
              "subsequence: a contiguous piece"),
             ("Maybe the lawyers recognized the scientists.", "The lawyers recognized the scientists.",
              "constituent: a whole clause")]
    clean = lambda s: s.replace(" .", ".").replace(" ,", ",")
    systems = [s for s in ORDER if s != "p2 pool"]
    fig, ax = plt.subplots(3, 1, figsize=(6.6, 6.6), sharex=True)
    for a, (p, h, kind) in zip(ax, picks):
        i = np.flatnonzero((d.premise.map(clean) == p) & (d.hypothesis.map(clean) == h))[0]
        assert y[i] == 1
        vals = [np.mean([blog.p_ent(l[i:i + 1])[0] for l in lp[(s, "hans")]]) for s in systems]
        a.barh(range(len(systems)), [100 * v for v in vals], color=[COLOR[s] for s in systems], height=0.7)
        for k, v in enumerate(vals):
            a.text(100 * v + 1.5 if v < 0.8 else 100 * v - 1.5, k, f"{100 * v:.0f}%", va="center",
                   ha="left" if v < 0.8 else "right", color=INK if v < 0.8 else "white", fontsize=8.5)
        a.axvline(50, color=MUTED, lw=0.8, ls=":")
        a.set_xlim(0, 100)
        a.set_title(f"Premise: {p}\nHypothesis: {h}     ({kind})", fontsize=9, loc="left")
        a.set_yticks(range(len(systems)), [NAME[s] for s in systems])
        a.invert_yaxis()
        a.grid(axis="y", visible=False)
    ax[-1].set_xlabel("probability the model gives to \"entailment\" %  (3 answers, renormalised; dotted: 50%)")
    fig.suptitle("Three HANS pairs. The correct answer is always: NOT entailed.", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "card")


def overlap():
    """Share of each label against word overlap: a trend over ordered bins, so lines, not bars."""
    df = pd.read_json(R / "blog_overlap.json")
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    x = np.arange(len(df))
    for lab, col, mk in zip(LAB, LCOL, ("o", "s", "^")):
        col = MUTED if lab == "neutral" else col
        ax.plot(x, 100 * df[lab], marker=mk, color=col, lw=2.0 if lab == "entailment" else 1.4, label=lab)
    ax.axhline(100 / 3, color=INK, lw=0.7, ls=":")
    ax.text(x[-1], 100 / 3 + 1.5, "dotted: each label overall (33%)", fontsize=7.5, color=MUTED, ha="right", va="bottom")
    e = 100 * df.entailment.iloc[-1]
    ax.annotate(f"{e:.0f}% entailment", (x[-1], e), xytext=(-8, 0), textcoords="offset points",
                ha="right", va="center", fontsize=8.5, color=LCOL[0], fontweight="bold")
    ax.set_xticks(x, [f"{b.replace('-<', '–<').replace('-', '–')}\n({100 * s:.1f}%)" for b, s in zip(df.bin, df.share)])
    ax.set_xlabel("share of hypothesis words that also appear in the premise  (in brackets: % of all pairs)")
    ax.set_ylabel("% of MNLI training pairs\nwith this label")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(fig, "overlap")


def tradeoff():
    """Per system: MNLI-matched accuracy (x) and HANS accuracy on entailed (filled) and not-entailed
    (open) pairs; the vertical gap is how much the answer follows word overlap rather than meaning."""
    if (R / "preds").exists():
        d, y = blog.hans_sets()
        lp = A.set_logp()
        mn = __import__("llm.data", fromlist=["load_mnli"]).load_mnli()["validation_matched"].label.to_numpy()
        vals = {s: (np.mean([100 * (l.argmax(1) == mn).mean() for l in lp[(s, "validation_matched")]]),
                    np.mean([100 * (l.argmax(1)[y == 0] == 0).mean() for l in lp[(s, "hans")]]),
                    np.mean([100 * (l.argmax(1)[y == 1] != 0).mean() for l in lp[(s, "hans")]])) for s in ORDER}
    else:   # predictions not on this machine: redraw from the numbers saved by an earlier full run
        import re
        txt = (R / "blog_tradeoff.txt").read_text().splitlines()
        vals = {s: tuple(map(float, re.findall(r"MNLI-m ([\d.]+), HANS entailed ([\d.]+), not entailed ([\d.]+)", t)[0]))
                for s, t in zip(ORDER, txt)}
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    rows = []
    for s in ORDER:
        m, ent, non = vals[s]
        rows.append(f"{NAME[s]}: MNLI-m {m:.1f}, HANS entailed {ent:.1f}, not entailed {non:.1f}, gap {ent - non:+.1f}")
        ax.plot([m, m], [non, ent], color=COLOR[s], lw=2, alpha=0.6)
        ax.plot(m, ent, "o", ms=8, color=COLOR[s])
        ax.plot(m, non, "o", ms=8, mfc="white", mec=COLOR[s], mew=1.8)
        off = {"p2 pool": ((-8, 0), "right"), "qwen0.5-0shot": ((9, 0), "left"), "olmo1-1shot": ((10, 0), "left")}
        (dx, dy), ha = off.get(s, ((0, 9), "center"))
        lab = NAME[s].replace(", ", ",\n") if s == "qwen0.5-0shot" else NAME[s]     # two lines: clears the BiLSTM bar
        ax.annotate(lab, (m, max(ent, non)), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center" if s in off else "bottom", color=COLOR[s], fontsize=8.5)
    ax.plot([], [], "o", color=MUTED, label="HANS, entailed pairs")
    ax.plot([], [], "o", mfc="white", mec=MUTED, mew=1.8, label="HANS, not-entailed pairs")
    ax.axhline(50, color=MUTED, lw=0.6, ls=":")
    ax.set_ylim(0, 112)
    ax.set_xlim(58, 90)
    ax.set_xlabel("MNLI matched validation accuracy %")
    ax.set_ylabel("HANS accuracy %")
    ax.legend(loc="lower right")
    save(fig, "tradeoff")
    print("\n".join(rows))
    if (R / "preds").exists():   # only a full run rewrites the saved numbers
        (R / "blog_tradeoff.txt").write_text("\n".join(rows) + "\n")


def size():
    """LoRA with more and more MNLI pairs (fold 0, 3 seeds): MNLI-m, HANS entailed / not entailed, ANLI."""
    t = pd.read_json(R / "blog_size.json")
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = lambda n: np.where(n == 0, 300, n)          # the untrained model drawn at the left edge
    series = [("validation_matched", "acc", INK, "MNLI matched", "o", "-"),
              ("hans", "ent", ORANGE, "HANS entailed", "o", "-"),
              ("hans", "non_lexi", ORANGE, "HANS not entailed: lexical overlap", "o", "--"),
              ("hans", "non_subs", RED, "HANS not entailed: subsequence", "s", "--"),
              ("hans", "non_cons", "#7a1a10", "HANS not entailed: constituent", "^", "--")]
    for sett, col, c, lab, mk, ls in series:
        g = t[t.set == sett].groupby("n_train")[col].agg(["mean", "std"]).reset_index()
        ax.errorbar(x(g.n_train), g["mean"], g["std"].fillna(0), color=c, ls=ls, marker=mk,
                    mfc="white" if ls == "--" else c, capsize=2, label=lab)
    ax.set_xscale("log")
    ticks = [300, 1000, 4000, 16000, 64000, 282552]
    ax.set_xticks(ticks, ["0\n(prompt)", "1k", "4k", "16k", "64k", "282k\n(full)"])
    ax.minorticks_off()
    ax.axhline(50, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("MNLI training pairs for LoRA (Qwen2.5-0.5B, ±SD over 3 seeds)")
    ax.set_ylim(0, 102)
    ax.set_ylabel("accuracy %")
    h, l = ax.get_legend_handles_labels()      # left column: the two upper lines; right: the three not-entailed kinds
    blank = matplotlib.lines.Line2D([], [], alpha=0)
    ax.legend(h[:2] + [blank] + h[2:], l[:2] + [""] + l[2:], ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False, columnspacing=1.5)
    save(fig, "size")


def confidence():
    """LoRA's confidence on its own mistakes: in-domain (MNLI-m) vs HANS vs ANLI."""
    lp = A.set_logp()
    d, y_h = blog.hans_sets()
    import robust
    y = {"validation_matched": __import__("llm.data", fromlist=["load_mnli"]).load_mnli()["validation_matched"].label.to_numpy(),
         "anli": robust.load("anli").label.to_numpy()}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bins = np.linspace(1 / 3, 1, 21)
    rows, shares = [], []
    for (name, title), col in zip((("validation_matched", "MNLI matched"), ("hans", "HANS (not entailed)"), ("anli", "ANLI")),
                                  (GREY, ORANGE, RED)):
        conf = []
        for l in lp[("lora", name)]:
            p = np.exp(l - np.logaddexp.reduce(l, 1, keepdims=True))
            pred = p.argmax(1)
            wrong = (pred != 0) if False else None
            if name == "hans":
                wrong = (pred == 0) & (y_h == 1)
            else:
                wrong = pred != y[name]
            conf.append(p.max(1)[wrong])
        c = np.concatenate(conf)
        rows.append(f"{title}: {len(c) / len(conf):.0f} errors per run, mean confidence {100 * c.mean():.1f}%, "
                    f"> 90%: {100 * (c > 0.9).mean():.1f}%")
        ax.hist(100 * c, bins=100 * bins, weights=np.full(len(c), 100 / len(c)), histtype="step", lw=1.6, color=col,
                label=title)
        shares.append(f"{title.split(' (')[0].replace(' matched', '')}: {100 * (c > 0.9).mean():.0f}%")
    ax.axvspan(90, 100, color=ORANGE, alpha=0.07, lw=0)
    ax.text(88.5, ax.get_ylim()[1] * 0.97, "wrong answers given\nwith > 90% confidence\n" + "\n".join(shares),
            ha="right", va="top", fontsize=7.5, color=INK, linespacing=1.35)
    ax.set_xlabel("LoRA's confidence on its wrong answers %")
    ax.set_ylabel("% of its wrong answers")
    ax.legend(loc="upper left")
    save(fig, "confidence")
    print("\n".join(rows))
    (R / "blog_confidence.txt").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["card", "overlap", "tradeoff", "confidence", "size"]:
        globals()[n]()
