"""Figures for the slides. Usage: python figures.py   (needs results/preds and project 2's robust outputs)

Every number shown is also printed by analyse.py (q1-q5). Writes PDFs and PNGs to results/figures/.
"""
import json

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyse as A
import robust
import run
from llm.data import load_mnli

OUT = run.RESULTS / "figures"
BLUE, ORANGE, AQUA, VIOLET, GREY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984", "#a31f34"
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 6.5, "lines.linewidth": 1.2, "lines.markersize": 3, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})

# one name and colour per system, on every slide
NAME = {"p2 pool": "P2 pool", "p2 rnn": "P2 BiLSTM", "p1 overlap siamese": "P1 best",
        "qwen0.5-0shot": "Qwen 0.5B, 0-shot", "qwen1.5-0shot": "Qwen 1.5B, 0-shot",
        "olmo1-1shot": "OLMo-2 1B, 1-shot", "lora": "Qwen 0.5B + LoRA"}
COLOR = {"p2 pool": GREY, "p2 rnn": MUTED, "p1 overlap siamese": "#bdbcb8", "qwen0.5-0shot": AQUA,
         "qwen1.5-0shot": BLUE, "olmo1-1shot": VIOLET, "lora": ORANGE}
MODEL = {"qwen2.5-0.5b": "Qwen2.5\n0.5B", "qwen2.5-1.5b": "Qwen2.5\n1.5B", "olmo2-1b": "OLMo-2\n1B", "smollm2-360m": "SmolLM2\n360M"}
FRAME = {"yesno": "yes/maybe/no", "letter": "A/B/C", "word": "label word", "tfn": "True/Neither/False"}
FCOL = {"yesno": BLUE, "letter": ORANGE, "word": AQUA, "tfn": GREY}


def save(fig, name, top=1.0):
    # drawn at 80% of the size the axes were laid out for: on a slide the figure is shown about
    # 5.8 inches wide, so its 6.5 pt text reads at about 6.5 pt instead of 5
    w, h = fig.get_size_inches()
    fig.set_size_inches(0.8 * w, 0.8 * h)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, top))
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def tune_fits():
    df = A.fits()
    df = df[(df.split == json.dumps({"name": "tune"})) & df.adapter.isna()].copy()
    df["acc"] = 100 * df.accuracy
    df["dec"] = df.decoder.map(lambda d: json.loads(d)["kind"])
    return df[df.dec == "score"]


def q1():
    df = tune_fits()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1), gridspec_kw=dict(width_ratios=[1.25, 1, 0.8]))
    # (a) framing x model, 0-shot vs 1 demonstration per label
    base = df[(df.choice == "random") & df.perm.isna() & (df.system == 0) & (df.k <= 1)]
    models = list(MODEL)
    for i, f in enumerate(FRAME):
        for j, m in enumerate(models):
            x = j + (i - 1.5) * 0.18
            z = base[(base.model == m) & (base.framing == f)]
            a0, a1 = z[z.k == 0].acc, z[z.k == 1].acc
            ax[0].plot([x], a0, "o", mfc="white", color=FCOL[f], ms=3.2)
            ax[0].errorbar([x], [a1.mean()], [a1.std()], fmt="o", color=FCOL[f], ms=3.2, elinewidth=0.8,
                           label=FRAME[f] if j == 0 else None)
    ax[0].axhline(100 / 3, color=MUTED, lw=0.6, ls=":")
    ax[0].set_xticks(range(len(models)), [MODEL[m] for m in models])
    ax[0].set_ylabel("tuning accuracy %")
    ax[0].set_title("open: 0-shot, filled: 1 demo/label (±SD)", fontsize=6)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=5.5, bbox_to_anchor=(0.5, 1.0))
    # (b) number of demonstrations, Qwen 0.5B
    q = df[(df.model == "qwen2.5-0.5b") & df.perm.isna() & (df.system == 0)]
    for f in ("yesno", "letter", "word"):
        r = q[(q.framing == f) & (q.choice == "random")].groupby("k").acc.agg(["mean", "std"]).fillna(0)
        ax[1].errorbar(r.index, r["mean"], r["std"], color=FCOL[f], marker="o", elinewidth=0.8, label=FRAME[f])
        kn = q[(q.framing == f) & (q.choice == "knn")].sort_values("k")
        ax[1].plot(kn.k, kn.acc, ls="--", marker="s", color=FCOL[f], ms=2.5, lw=0.8)
    ax[1].set_xscale("symlog", linthresh=1)
    ax[1].set_xticks([0, 1, 2, 4, 8], ["0", "1", "2", "4", "8"])
    ax[1].set_xlabel("demonstrations per label (Qwen 0.5B)")
    ax[1].set_title("solid: random (±SD), dashed: most similar", fontsize=6)
    # (c) order: same 3 sets, all 6 orders
    o = df[df.perm.notna()]
    for i, f in enumerate(("yesno", "letter")):
        for s, mk in zip(run.SEEDS, "o^s"):
            z = o[(o.framing == f) & (o.choice_seed == s)]
            ax[2].plot(i + (s - 1) * 0.15 + np.zeros(len(z)), z.acc, mk, color=FCOL[f], ms=2.6, alpha=0.8, mfc="none")
    ax[2].set_xticks([0, 1], [FRAME["yesno"], FRAME["letter"]])
    ax[2].set_xlim(-0.5, 1.5)
    ax[2].set_title("3 sets (marker) x 6 orders", fontsize=6)
    save(fig, "q1_prompting", top=0.9)


def q2():
    df = A.fits("lora")
    df = df[df.split == json.dumps({"name": "tune"})].copy()
    base = {k: v for k, v in __import__("lora").BASE.items() if k != "seed"}
    df["change"] = df.apply(lambda r: ", ".join(f"{k}={r[k]}" for k in base if r[k] != base[k]) or "base", axis=1)
    df["acc"] = 100 * df.accuracy
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1.1, 1, 0.9]))
    # (a) one change at a time, paired by seed
    b = df[df.change == "base"].set_index("seed").acc
    one = df[(df.n_train == 16000) & (df.change != "base")]
    rows = []
    for c, g in one.groupby("change"):
        d = g.set_index("seed").acc - b
        rows.append((c, d.mean(), d.std(), g.n_trainable.iloc[0], g.train_seconds.mean()))
    rows.sort(key=lambda r: r[1])
    for i, (c, m, s, _, _) in enumerate(rows):
        ax[0].errorbar([m], [i], xerr=[s], fmt="o", color=ORANGE if m > 0 else GREY, ms=3, elinewidth=0.8)
    lab = lambda c: c.replace("alpha=", "α ").replace("r=", "r ").replace("lr=", "lr ").replace("targets=all", "all projections") \
        .replace("epochs=", "epochs ").replace("loss=all", "loss on all tokens").replace("framing=", "").replace("batch_size=", "batch ") \
        .replace("dropout=", "dropout ")
    ax[0].set_yticks(range(len(rows)), [lab(r[0]) for r in rows], fontsize=5.5)
    ax[0].axvline(0, color=MUTED, lw=0.6)
    ax[0].set_xlabel(f"Δ tuning acc. vs base ({b.mean():.1f}%), pp ±SD (3 seeds)")
    # (b) training size, base and combined settings
    sz = df[df.change.isin(["base"]) | df.change.str.fullmatch(r"n_train=\d+")]
    r = sz.groupby("n_train").acc.agg(["mean", "std"])
    ax[1].errorbar(r.index, r["mean"], r["std"], marker="o", color=GREY, elinewidth=0.8, label="base: r 8, attention")
    comb = {"r=32, alpha=64, n_train=64000": ("r 32, α 64", BLUE), "framing=letter, r=32, alpha=64, n_train=64000": ("+ A/B/C", AQUA),
            "r=32, alpha=64, targets=all, n_train=64000": ("+ all proj. (chosen)", ORANGE)}
    for c, (l, col) in comb.items():
        g = df[df.change == c].acc
        ax[1].errorbar([64000 * {"r 32, α 64": 1.0, "+ A/B/C": 1.12, "+ all proj. (chosen)": 1.25}[l]], [g.mean()], [g.std()],
                       fmt="o", color=col, ms=3, elinewidth=0.8, label=l)
    bench = A.fits()
    bench = bench[bench.adapter.notna() & bench.split.str.contains("bench")]
    ax[1].plot([282552], [100 * bench.accuracy.iloc[0]], "*", color=ORANGE, ms=6, label="chosen, full fold")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("training pairs")
    ax[1].set_ylabel("tuning acc. %")
    ax[1].set_ylim(75, 89)       # headroom: the legend sits above the curve's low end
    ax[1].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax[1].legend(fontsize=5, loc="upper left", handlelength=1.5, borderaxespad=0.2)
    # (c) curves of the 256k runs: held-out vs training items (600 each)
    seed_col = {0: ORANGE, 1: "#8a3c14", 2: "#f2a578"}
    for _, row in df[df.n_train == 256000].sort_values("seed").iterrows():
        c = pd.DataFrame(json.loads((run.RESULTS / "lora" / f"{row.key}.json").read_text())["curve"])
        ax[2].plot(c.epoch, 100 * c.heldout_acc, color=seed_col[row.seed], lw=0.9, label=f"seed {row.seed}")
        ax[2].plot(c.epoch, 100 * c.train_acc, color=seed_col[row.seed], lw=0.9, ls="--")
    from matplotlib.lines import Line2D
    style = [Line2D([], [], color=MUTED, lw=0.9), Line2D([], [], color=MUTED, lw=0.9, ls="--")]
    h, l = ax[2].get_legend_handles_labels()
    ax[2].legend(h + style, l + ["tuning", "training"], ncol=3, fontsize=5, loc="lower center",
                 bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=0.8)
    ax[2].set_xlabel("epoch (256k pairs)")
    save(fig, "q2_lora")


def q3():
    sc = A.fold_scores()
    order = sorted(sc, key=lambda k: sc[k].mean())
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.1), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for i, k in enumerate(order):
        v = 100 * sc[k]
        ax[0].plot(v, i + np.linspace(-0.15, 0.15, len(v)), "o", color=COLOR[k], ms=2, alpha=0.6)
        ax[0].plot([v.mean()], [i], "|", color=INK, ms=8, mew=1.2)
        ax[0].text(v.max() + 0.6, i, f"{v.mean():.1f}", va="center", fontsize=6)
    ax[0].set_yticks(range(len(order)), [NAME[k] for k in order])
    ax[0].set_xlabel("held-out fold accuracy % (15 folds)")
    # (b) accuracy vs inference cost on one A100 (3,000 tuning pairs, bench runs)
    df = A.fits()
    b = df[df.split.str.contains("bench")]
    for _, r in b.iterrows():
        k = "lora" if isinstance(r.adapter, str) else next(n for n, c in run.FINAL.items() if c["model"] == r.model and c["framing"] == r.framing)
        ms = 1000 * r.seconds / r.n
        ax[1].plot([ms], [100 * sc[k].mean()], "o", color=COLOR[k], ms=4)
        ax[1].annotate(f"{NAME[k]}\n{r.prompt_tokens_mean:.0f} tok., {r.peak_gb:.1f} GB", (ms, 100 * sc[k].mean()),
                       xytext=(4, -3), textcoords="offset points", fontsize=5)
    ax[1].set_xlabel("ms per item (A100)")
    ax[1].set_ylabel("CV accuracy %")
    ax[1].set_xlim(0, 16)
    save(fig, "q3_systems")


def q4():
    lp = A.set_logp()
    systems = ["p2 pool", "p2 rnn", *run.FINAL, "lora"]
    mn = load_mnli()
    sets = {"validation_matched": mn["validation_matched"], "snli": robust.load("snli"), "anli": robust.load("anli"),
            "hans": robust.load("hans")}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1]))
    w = 0.13
    for i, s in enumerate(systems):
        for j, (n, d) in enumerate(sets.items()):
            y = d.label.to_numpy()
            acc = [100 * (((l.argmax(1) == 0) == (y == 0)) if n == "hans" else (l.argmax(1) == y)).mean() for l in lp[(s, n)]]
            ax[0].bar(j + (i - 2.5) * w, np.mean(acc), w, color=COLOR[s], label=NAME[s] if j == 0 else None)
    ax[0].set_xticks(range(4), ["MNLI-m", "SNLI", "ANLI", "HANS\n(2-way)"])
    ax[0].axhline(100 / 3, color=MUTED, lw=0.6, ls=":", xmax=0.75)
    ax[0].set_ylabel("accuracy %")
    ax[0].set_title("accuracy by set", fontsize=6)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=6, fontsize=5.5, bbox_to_anchor=(0.5, 1.0))
    h = sets["hans"]
    y = h.label.to_numpy()
    for i, s in enumerate(systems):
        for j, heur in enumerate(("lexical_overlap", "subsequence", "constituent")):
            m = (h.heuristic.to_numpy() == heur) & (y == 1)
            acc = [100 * (l.argmax(1)[m] != 0).mean() for l in lp[(s, "hans")]]
            ax[1].bar(j + (i - 2.5) * w, np.mean(acc), w, color=COLOR[s])
    ax[1].set_xticks(range(3), ["lexical\noverlap", "subse-\nquence", "consti-\ntuent"])
    ax[1].set_ylabel("% correct")
    ax[1].set_title("HANS, non-entailed pairs", fontsize=6)
    para = pd.read_json(robust.DATA / "paraphrases.jsonl", lines=True)
    yp = para.label.to_numpy()
    for i, s in enumerate(systems):
        for j, (side, lex) in enumerate((("p", 40), ("p", 80), ("h", 40), ("h", 80))):
            ok = para[f"{side}{lex}_mutual"].to_numpy()
            d = [100 * ((b.argmax(1)[ok] == yp[ok]).mean() - (a.argmax(1)[ok] == yp[ok]).mean())
                 for a, b in zip(lp[(s, "para-orig")], lp[(s, f"para-{side}-{lex}")])]
            ax[2].bar(j + (i - 2.5) * w, np.mean(d), w, color=COLOR[s])
    ax[2].set_xticks(range(4), ["prem.\nlex 40", "prem.\nlex 80", "hyp.\nlex 40", "hyp.\nlex 80"])
    ax[2].set_ylabel("Δ accuracy, pp")
    ax[2].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax[2].set_title("faithful paraphrases vs original", fontsize=6)
    save(fig, "q4_robust", top=0.86)


def q5():
    lp = A.set_logp()
    mn = load_mnli()
    ys = {"MNLI matched": ("validation_matched", mn["validation_matched"].label.to_numpy()),
          "ANLI": ("anli", robust.load("anli").label.to_numpy())}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1))
    for a, (title, (n, y)) in zip(ax[:2], ys.items()):
        for s in ["p2 rnn", "qwen1.5-0shot", "olmo1-1shot", "lora"]:
            l = lp[(s, n)][0]
            p = np.exp(l - np.logaddexp.reduce(l, 1, keepdims=True))
            o = np.argsort(-p.max(1), kind="stable")
            cum = np.cumsum((p.argmax(1) == y)[o]) / np.arange(1, len(y) + 1)
            cov = np.arange(1, len(y) + 1) / len(y)
            a.plot(cov[50:], 100 * cum[50:], color=COLOR[s], label=NAME[s])
        a.set_xlabel("coverage (most confident first)")
        a.set_title(title, fontsize=6.5)
    ax[0].set_ylabel("accuracy on answered items %")
    ax[0].legend(fontsize=5.2)
    # reliability on ANLI vs MNLI for LoRA
    for (title, (n, y)), ls, col, mk in zip(ys.items(), ("-", "--"), (ORANGE, INK), ("o", "s")):
        l = lp[("lora", n)][0]
        p = np.exp(l - np.logaddexp.reduce(l, 1, keepdims=True))
        conf, hit = p.max(1), p.argmax(1) == y
        edges = np.linspace(1 / 3, 1, 9)
        mids, accs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 20:
                mids.append(conf[m].mean()), accs.append(hit[m].mean())
        ax[2].plot(100 * np.array(mids), 100 * np.array(accs), linestyle=ls, marker=mk, color=col, label=f"LoRA, {title}")
    ax[2].plot([33, 100], [33, 100], color=MUTED, lw=0.6, ls=":")
    ax[2].set_xlabel("confidence %")
    ax[2].set_ylabel("accuracy %")
    ax[2].legend(fontsize=5.2, handlelength=3, loc="upper left")
    ax[2].set_title("reliability (LoRA)", fontsize=6.5)
    save(fig, "q5_selective")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    for s in sys.argv[1:] or ["q1", "q2", "q3", "q4", "q5"]:
        globals()[s]()
