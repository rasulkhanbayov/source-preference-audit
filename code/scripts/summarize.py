"""Aggregate dose-response results over seeds: mean ± std of nDCG@10, RelΔ@10, human share, selected LLM share."""
import argparse
import collections
import json
import os

import numpy as np

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "dose")


def load(ds, tag=""):
    path = os.path.join(RUNS, ds, f"results{'_' + tag if tag else ''}.jsonl")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def table(rows, prefix="", methods=None):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["method"], r["p"])].append(r)
    methods = methods or sorted({m for m, _ in groups})
    shares = sorted({p for _, p in groups})
    print(f"{'method':18s}" + "".join(f"  p={p:<4g}{'':16s}" for p in shares))
    for m in methods:
        line = f"{m:18s}"
        for p in shares:
            g = groups.get((m, p), [])
            rd = [r.get(prefix + "reldelta@10") for r in g if r.get(prefix + "reldelta@10") is not None]
            nd = [r.get(prefix + "ndcg@10_human_corpus") for r in g if r.get(prefix + "ndcg@10_human_corpus") is not None]
            line += (f"  {np.mean(rd):+6.1f}±{np.std(rd):4.1f} {np.mean(nd):.3f} n{len(rd)}" if rd else f"  {'-':>24s}")
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["fiqa", "nfcorpus", "scifact"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--prefix", default="", help="e.g. 'dev_', 'proj_', 'proj_dev_'")
    ap.add_argument("--methods", nargs="+", default=None)
    a = ap.parse_args()
    for ds in a.datasets:
        rows = load(ds, a.tag)
        if rows:
            print(f"\n=== {ds} [{a.tag or 'main'}] {a.prefix or 'test'}  (RelΔ@10 mean±std, nDCG@10, n seeds)")
            table(rows, a.prefix, a.methods)
