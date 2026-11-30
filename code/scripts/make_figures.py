"""Paper figures from runs/c1 (static PDF, light surface, ACM single column = 3.33 in).

fig_shifts.pdf  Seed-level shift of PR_H on unseen pairs (p=1 − p=0) per retriever × condition: per-seed point with
                query-bootstrap 95% CI, plus mean; shows sign heterogeneity and that seeds disagree beyond their CIs.
fig_dose.pdf    Dose curves PR_H(unseen) vs LLM share p, mean ± seed range, for retrievers with all five shares.

Palette: reference categorical slots 1–4 (validated: CVD ΔE ≥ 9.1, normal ΔE ≥ 22.9; contrast WARN on aqua/yellow →
every series also carries a distinct marker and a direct text label).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synweb.pairwise import paired_diff  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "c1")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "paper", "figures")
CACHE = os.path.join(RUNS, "shift_cache.json")

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"contriever": "#2a78d6", "e5unsup": "#eb6834", "contriever_cos": "#1baf7a", "simcse": "#eda100"}
MARK = {"contriever": "o", "e5unsup": "s", "contriever_cos": "^", "simcse": "D"}
NAME = {"contriever": "Contriever", "e5unsup": "E5-unsup", "contriever_cos": "Contriever-cos", "simcse": "SimCSE"}
COND = {"fiqa_llama": "FiQA · Llama-2", "nfcorpus_llama": "NFCorpus · Llama-2", "scifact_llama": "SciFact · Llama-2",
        "nfcorpus_smol": "NFCorpus · SmolLM2", "scifact_smol": "SciFact · SmolLM2"}
CELLS = [(c, b) for c in COND for b in COLOR]
SEEDS = (0, 1, 2)
SHARES = (0, 0.25, 0.5, 0.75, 1)

plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def load_pairs(cond, label):
    path = os.path.join(RUNS, cond, "pairs", f"{label}.jsonl")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else None


def shifts():
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    for cond, base in CELLS:
        for s in SEEDS:
            key = f"{cond}|{base}|{s}"
            if key in cache:
                continue
            hi, lo = load_pairs(cond, f"{base}_none_p1_s{s}"), load_pairs(cond, f"{base}_none_p0_s{s}")
            if hi and lo:
                cache[key] = list(paired_diff(hi, lo, "unseen"))
    json.dump(cache, open(CACHE, "w"))
    return cache


def results(cond):
    path = os.path.join(RUNS, cond, "results.jsonl")
    return {json.loads(line)["label"]: json.loads(line) for line in open(path)} if os.path.exists(path) else {}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.6)


def fig_shifts(cache):
    rows = [(c, b) for c, b in CELLS if any(f"{c}|{b}|{s}" in cache for s in SEEDS)]
    fig, ax = plt.subplots(figsize=(3.33, 0.19 * len(rows) + 0.55))
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ylabels = []
    for i, (cond, base) in enumerate(rows):
        y = len(rows) - 1 - i
        vals = []
        for j, s in enumerate(SEEDS):
            r = cache.get(f"{cond}|{base}|{s}")
            if not r:
                continue
            d, lo, hi, _ = r
            vals.append(d)
            yy = y + (j - 1) * 0.17
            ax.plot([lo, hi], [yy, yy], color=COLOR[base], lw=0.8, alpha=0.6, solid_capstyle="round", zorder=2)
            ax.plot(d, yy, MARK[base], ms=2.6, color=COLOR[base], mec="white", mew=0.3, zorder=3)
        ax.plot(np.mean(vals), y, "|", ms=8, mew=1.6, color=INK, zorder=4)
        ylabels.append(f"{COND[cond]}  {NAME[base]}")
    ax.set_yticks(range(len(rows) - 1, -1, -1))
    ax.set_yticklabels(ylabels, fontsize=5.8)
    for t, (_, base) in zip(ax.get_yticklabels(), rows):
        t.set_color(INK)
    for k in range(1, len(COND)):  # separate conditions
        boundary = [i for i, (c, _) in enumerate(rows) if c == list(COND)[k]]
        if boundary:
            ax.axhline(len(rows) - boundary[0] - 0.5, color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel("Δ human-preference rate on unseen docs (p = 1 vs 0)\n"
                  "< 0: toward LLM text   > 0: toward human text", fontsize=6.3)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker=MARK[b], color=COLOR[b], lw=0, ms=3.5, label=NAME[b]) for b in COLOR]
    handles.append(plt.Line2D([], [], marker="|", color=INK, lw=0, ms=7, mew=1.5, label="mean of 3 seeds"))
    ax.legend(handles=handles, fontsize=5.6, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.32, 1.0),
              handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "fig_shifts.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_dose():
    conds = ["fiqa_llama", "nfcorpus_llama", "nfcorpus_smol"]
    fig, axes = plt.subplots(1, 3, figsize=(3.33, 1.45), sharey=True)
    for ax, cond in zip(axes, conds):
        res = results(cond)
        ax.axhline(0.5, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=4)
        for base in ("contriever", "e5unsup"):
            m, lo, hi = [], [], []
            for p in SHARES:
                v = [res[f"{base}_none_p{p:g}_s{s}"]["pr_unseen"][0] for s in SEEDS if f"{base}_none_p{p:g}_s{s}" in res]
                m.append(np.mean(v))
                lo.append(min(v))
                hi.append(max(v))
            ax.fill_between(SHARES, lo, hi, color=COLOR[base], alpha=0.15, lw=0, zorder=2)
            ax.plot(SHARES, m, color=COLOR[base], lw=1.2, marker=MARK[base], ms=3, mec="white", mew=0.3, zorder=3)
        ax.set_title(COND[cond], fontsize=6.2, color=INK, pad=2)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlim(-0.05, 1.05)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        style(ax)
    axes[0].set_ylabel("Human-preference rate\n(unseen docs)", fontsize=6.2)
    axes[1].set_xlabel("LLM share of generation pool, p", fontsize=6.2)
    handles = [plt.Line2D([], [], marker=MARK[b], color=COLOR[b], lw=1.2, ms=3, label=NAME[b] + " (mean, seed range)")
               for b in ("contriever", "e5unsup")]
    handles.append(plt.Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2)), label="no preference (0.5)"))
    fig.legend(handles=handles, fontsize=5.6, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14),
               handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_dose.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = shifts()
    fig_shifts(c)
    fig_dose()
    print("wrote", sorted(os.listdir(OUT)))
