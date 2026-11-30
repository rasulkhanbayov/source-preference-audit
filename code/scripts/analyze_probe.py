"""Twin-probe validity and label-free projection effect across retrievers (runs/probe/<ds>/results.jsonl)."""
import json
import os

import numpy as np
from scipy import stats

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "probe")
DATASETS = ["nfcorpus", "scifact", "fiqa"]


def load():
    rows = []
    for ds in DATASETS:
        path = os.path.join(RUNS, ds, "results.jsonl")
        if os.path.exists(path):
            rows += [{**json.loads(line), "dataset": ds} for line in open(path)]
    return rows


def agreement(rows, truth="ref_reldelta@10", est="probe_reldelta@10", label=""):
    a = np.array([r[truth] for r in rows])
    b = np.array([r[est] for r in rows])
    pr, pp = stats.pearsonr(a, b)
    sr, sp = stats.spearmanr(a, b)
    big = np.abs(a) >= 10
    print(f"{label:28s} n={len(a):2d}  Pearson {pr:+.2f} (p={pp:.3f})  Spearman {sr:+.2f} (p={sp:.3f})  "
          f"sign {np.mean(np.sign(a) == np.sign(b)):.2f}  sign|true|>=10 {np.mean(np.sign(a[big]) == np.sign(b[big])) if big.any() else float('nan'):.2f} (n={big.sum()})  "
          f"MAE {np.mean(np.abs(a - b)):.1f}")


def projection(rows, label=""):
    raw = np.array([r["reldelta@10"] for r in rows])
    proj = np.array([r["proj_reldelta@10"] for r in rows])
    nd_raw = np.array([r["ndcg@10_human_corpus"] for r in rows])
    nd_proj = np.array([r["proj_ndcg@10_human_corpus"] for r in rows])
    w = stats.wilcoxon(np.abs(raw), np.abs(proj))
    print(f"{label:28s} n={len(raw):2d}  |bias| {np.mean(np.abs(raw)):5.1f} -> {np.mean(np.abs(proj)):5.1f}  "
          f"(reduced in {np.mean(np.abs(proj) < np.abs(raw)):.0%}, Wilcoxon p={w.pvalue:.3f})  "
          f"nDCG {np.mean(nd_raw):.3f} -> {np.mean(nd_proj):.3f} (max drop {np.max(nd_raw - nd_proj):+.3f})")


if __name__ == "__main__":
    rows = load()
    print("== Twin probe vs true (Cocktail) bias, same docs, RelΔ@10")
    agreement(rows, label="all")
    for ds in DATASETS:
        agreement([r for r in rows if r["dataset"] == ds], label=ds)
    for kind in ("zero_shot", "trained"):
        agreement([r for r in rows if r.get("kind") == kind], label=kind)
    print("\n== Probe on FiQA 20k sub-corpus vs FULL-corpus true bias")
    agreement([r for r in rows if r["dataset"] == "fiqa"], truth="reldelta@10", label="fiqa full")
    print("\n== Label-free projection (SmolLM2 twin direction), true bias on full corpus")
    projection(rows, label="all")
    for ds in DATASETS:
        projection([r for r in rows if r["dataset"] == ds], label=ds)
    for kind in ("zero_shot", "trained"):
        projection([r for r in rows if r.get("kind") == kind], label=kind)
