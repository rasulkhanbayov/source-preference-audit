"""Candidate paper figures in the figures4papers house style, built only from data in runs/.

Style conventions (spines, frameless legends, black-edged bars with printed values, filled uncertainty bands, 300 dpi
export) are adapted from figures4papers by Chen Liu, https://github.com/ChenLiu-1996/figures4papers, licensed
CC BY-NC 4.0. Its palette failed our colour-blind validator (lightness band, chroma floor), so we keep our validated
palette from make_figures.py.

Outputs (paper/figures/): f4p_shifts, f4p_dose, f4p_probe, f4p_style_exposure  (.pdf and .png)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import make_figures as base  # noqa: E402  (data loaders, palette, labels)
from synweb.pairwise import corrected_exposure  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
OUT = os.path.join(ROOT, "paper", "figures")
INK, INK2 = base.INK, base.INK2
COLOR, MARK, NAME, COND = base.COLOR, base.MARK, base.NAME, base.COND
# One colour key for the whole paper: hue marks a retriever only (COLOR). In the probe figure, colour marks the model
# (trained Contriever in its blue, public zero-shot models in neutral grey) and marker shape marks the corpus.
DS_MARK = {"fiqa": "o", "nfcorpus": "s", "scifact": "D"}
ZS_COLOR = "#c3c2b7"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"], "font.size": 7.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.9,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.9, "ytick.major.width": 0.9,
})


def load_pairs(cond, label):
    with open(os.path.join(ROOT, "runs", "c1", cond, "pairs", f"{label}.jsonl")) as f:
        return [json.loads(line) for line in f]


def finalize(fig, name):
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_shifts(cache):
    rows = [(c, b) for c, b in base.CELLS if any(f"{c}|{b}|{s}" in cache for s in base.SEEDS)]
    fig, ax = plt.subplots(figsize=(3.33, 0.2 * len(rows) + 0.6))
    for i, (cond, b) in enumerate(rows):
        y = len(rows) - 1 - i
        seeds = [cache[f"{cond}|{b}|{s}"][0] for s in base.SEEDS if f"{cond}|{b}|{s}" in cache]
        m = float(np.mean(seeds))
        ax.barh(y, m, height=0.62, color=COLOR[b], edgecolor="black", linewidth=0.6, zorder=2)
        ax.scatter(seeds, [y] * len(seeds), s=7, color="white", edgecolor="black", linewidth=0.5, zorder=3)
        ax.text(0.425, y, f"{m:+.3f}", va="center", ha="right", fontsize=5.6, color=INK)  # value column
    ax.axvline(0, color="black", lw=0.9, zorder=4)
    ax.set_yticks(range(len(rows) - 1, -1, -1))
    ax.set_yticklabels([f"{COND[c]}  {NAME[b]}" for c, b in rows], fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.2, 0.43)
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3])
    ax.text(0.425, len(rows) - 0.35, "mean", ha="right", va="bottom", fontsize=5.6, color=INK2)
    ax.set_xlabel("Change in human preference on unseen docs (p = 1 vs 0)\n"
                  "left of 0 means toward LLM text, right means toward human text", fontsize=6.3)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[b], edgecolor="black", lw=0.6, label=NAME[b]) for b in COLOR]
    handles.append(plt.Line2D([], [], marker="o", lw=0, ms=3, mfc="white", mec="black", mew=0.5, label="single seed"))
    ax.legend(handles=handles, fontsize=5.6, ncol=3, loc="lower center", bbox_to_anchor=(0.35, 1.0), handlelength=1.2,
              columnspacing=0.8)
    finalize(fig, "f4p_shifts")


def fig_dose():
    conds = ["fiqa_llama", "nfcorpus_llama", "nfcorpus_smol"]
    fig, axes = plt.subplots(1, 3, figsize=(3.33, 1.5), sharey=True)
    for ax, cond in zip(axes, conds):
        res = base.results(cond)
        ax.axhline(0.5, color="black", lw=0.8, ls=(0, (3, 2)), zorder=1)
        for b in ("contriever", "e5unsup"):
            v = np.array([[res[f"{b}_none_p{p:g}_s{s}"]["pr_unseen"][0] for s in base.SEEDS] for p in base.SHARES])
            m, sd = v.mean(1), v.std(1, ddof=1)
            ax.fill_between(base.SHARES, m - sd, m + sd, color=COLOR[b], alpha=0.2, lw=0)
            ax.plot(base.SHARES, m, color=COLOR[b], lw=1.6, marker=MARK[b], ms=3.2, mec="black", mew=0.4)
        ax.set_title(COND[cond].replace(" · ", " / "), fontsize=6.2, pad=2)
        ax.set_xticks([0, 0.5, 1])
    axes[0].set_ylabel("Human preference\n(unseen docs)", fontsize=6.6)
    axes[1].set_xlabel("LLM share of the generation pool, p", fontsize=6.6)
    handles = [plt.Line2D([], [], color=COLOR[b], lw=1.6, marker=MARK[b], ms=3.2, mec="black", mew=0.4,
                          label=NAME[b]) for b in ("contriever", "e5unsup")]
    handles.append(plt.Line2D([], [], color="black", lw=0.8, ls=(0, (3, 2)), label="no preference"))
    fig.legend(handles=handles, fontsize=6.0, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1), columnspacing=0.8)
    finalize(fig, "f4p_dose")


def fig_probe():
    rows = []
    for ds in ("fiqa", "nfcorpus", "scifact"):
        path = os.path.join(ROOT, "runs", "probe", ds, "results.jsonl")
        rows += [{**json.loads(line), "dataset": ds} for line in open(path)]
    x = np.array([r["ref_reldelta@10"] for r in rows])
    y = np.array([r["probe_reldelta@10"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.33, 2.5))
    lim = (min(x.min(), y.min()) - 5, max(x.max(), y.max()) + 5)
    ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color="#c3c2b7", lw=0.6, zorder=0)
    ax.axvline(0, color="#c3c2b7", lw=0.6, zorder=0)
    for r in rows:
        ax.scatter(r["ref_reldelta@10"], r["probe_reldelta@10"], s=18, marker=DS_MARK[r["dataset"]],
                   color=ZS_COLOR if r["kind"] == "zero_shot" else COLOR["contriever"], edgecolor="black",
                   linewidth=0.4, zorder=3)
    rp, rs = stats.pearsonr(x, y)[0], stats.spearmanr(x, y)[0]
    ax.text(0.04, 0.96, f"Pearson {rp:.2f}\nSpearman {rs:.2f}\nn = {len(x)}", transform=ax.transAxes, va="top",
            fontsize=6.6, color=INK)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("True source bias, Rel$\\Delta$@10 (Cocktail rewrites)", fontsize=6.8)
    ax.set_ylabel("Twin probe, Rel$\\Delta$@10 (SmolLM2 twins)", fontsize=6.8)
    handles = [plt.Line2D([], [], marker=DS_MARK[d], lw=0, ms=4.5, color="white", mec="black", mew=0.6, label=n)
               for d, n in (("fiqa", "FiQA"), ("nfcorpus", "NFCorpus"), ("scifact", "SciFact"))]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor=ZS_COLOR, edgecolor="black", lw=0.4, label="public, zero-shot"),
                plt.Rectangle((0, 0), 1, 1, facecolor=COLOR["contriever"], edgecolor="black", lw=0.4,
                              label="trained Contriever"),
                plt.Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2)), label="probe = truth")]
    ax.legend(handles=handles, fontsize=6.0, loc="lower right", handletextpad=0.3)
    finalize(fig, "f4p_probe")


def fig_style_exposure(cache):
    conds = [("fiqa_llama", "FiQA · Llama-2"), ("nfcorpus_llama", "NFCorpus · Llama-2"), ("nfcorpus_smol", "NFCorpus · SmolLM2")]
    bases = ("contriever", "e5unsup")
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.7), sharey=True)
    for ax, b in zip(axes, bases):
        xs = np.arange(len(conds))
        style, expo = [], []
        for cond, _ in conds:
            style.append([cache[f"{cond}|{b}|{s}"][0] for s in base.SEEDS])
            res = base.results(cond)
            # Placebo-corrected exposure contrast (synweb.pairwise.corrected_exposure), as in Table 3.
            expo.append([corrected_exposure(*(load_pairs(cond, f"{b}_none_p{p}_s{s}") for p in ("0.5", "0", "1")))[0]
                         for s in base.SEEDS])
        for k, (vals, label, hatch, off) in enumerate(((style, "style (p = 1 vs 0, unseen docs)", "", -0.19),
                                                       (expo, "exposure (seen as human vs as LLM, corrected)", "////", 0.19))):
            m = [np.mean(v) for v in vals]
            sd = [np.std(v, ddof=1) for v in vals]
            ax.bar(xs + off, m, width=0.36, yerr=sd, color=COLOR[b] if k == 0 else "white", hatch=hatch,
                   edgecolor=COLOR[b] if k == 1 else "black", linewidth=0.7, error_kw={"lw": 0.7, "capsize": 1.5},
                   label=label, zorder=2)
        ax.axhline(0, color="black", lw=0.9, zorder=3)
        # FiQA has only 279 seen test pairs, so its exposure estimate has wide query-level intervals.
        ax.annotate("few seen\npairs", (xs[0] + 0.19, max(0.0, max(expo[0])) + 0.015), ha="center", va="bottom", fontsize=6.0,
                    color=INK2)
        ax.set_xticks(xs)
        ax.set_xticklabels([n.replace(" · ", "\n") for _, n in conds], fontsize=6.0)
        ax.set_title(NAME[b], fontsize=6.6, pad=2)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Change in human preference", fontsize=6.4)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=INK2, edgecolor="black", lw=0.6, label="style shift $\\Delta$ (unseen docs)"),
         plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="////", lw=0.6,
                       label="exposure $C^*$ (corrected)")]
    fig.legend(handles=h, fontsize=6.0, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08), columnspacing=0.9)
    finalize(fig, "f4p_style_exposure")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cache = base.shifts()
    fig_shifts(cache)
    fig_dose()
    fig_probe()
    fig_style_exposure(cache)
    print("wrote", sorted(f for f in os.listdir(OUT) if f.startswith("f4p_")))
