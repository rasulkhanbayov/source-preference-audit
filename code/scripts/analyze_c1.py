"""C1 analysis: dose-response of pairwise source preference on UNSEEN test pairs, across seeds, retrievers and
contamination sources; exposure contrast; Xion-style control. Reads runs/c1/<dataset>_<contam>/.

For each (condition, retriever) the per-seed paired shift PR_H(p=1) − PR_H(p=0) on unseen pairs is reported with its
query-clustered bootstrap CI, then mean ± std over seeds.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synweb.pairwise import paired_diff  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "c1")
CONDS = ["fiqa_llama", "nfcorpus_llama", "scifact_llama", "nfcorpus_smol", "scifact_smol"]
BASES = ["contriever", "e5unsup"]
SHARES = [0, 0.25, 0.5, 0.75, 1]


def results(cond):
    path = os.path.join(RUNS, cond, "results.jsonl")
    return {json.loads(line)["label"]: json.loads(line) for line in open(path)} if os.path.exists(path) else {}


def pairs(cond, label):
    path = os.path.join(RUNS, cond, "pairs", f"{label}.jsonl")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else None


def fmt(m, s, n):
    return f"{m:+.3f}±{s:.3f} (n={n})" if n else "-"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    print("== Dose curve: PR_H on unseen pairs, mean over seeds (p = 0 .25 .5 .75 1)")
    for cond in CONDS:
        res = results(cond)
        for b in BASES:
            cells = []
            for p in SHARES:
                v = [res[f"{b}_none_p{p:g}_s{s}"]["pr_unseen"][0] for s in a.seeds
                     if f"{b}_none_p{p:g}_s{s}" in res and "pr_unseen" in res[f"{b}_none_p{p:g}_s{s}"]]
                cells.append(f"{np.mean(v):.3f}" if v else "  -  ")
            # Monotonic trend over the dose: Spearman of PR_H(unseen) on p across all seeds' runs.
            xs, ys = [], []
            for p in SHARES:
                for s in a.seeds:
                    r = res.get(f"{b}_none_p{p:g}_s{s}")
                    if r and "pr_unseen" in r:
                        xs.append(p)
                        ys.append(r["pr_unseen"][0])
            rho = stats.spearmanr(xs, ys) if len(set(xs)) > 2 else None
            trend = f"Spearman ρ {rho.statistic:+.2f} (p={rho.pvalue:.3f}, n={len(xs)})" if rho else ""
            print(f"  {cond:15s} {b:10s} " + " ".join(cells) + "   " + trend)

    print("\n== Paired shift p=1 − p=0 on unseen pairs (per seed: point [CI], then mean±std)")
    for cond in CONDS:
        for b in BASES:
            per = []
            for s in a.seeds:
                hi, lo = pairs(cond, f"{b}_none_p1_s{s}"), pairs(cond, f"{b}_none_p0_s{s}")
                if hi and lo:
                    per.append(paired_diff(hi, lo, "unseen"))
            if not per:
                continue
            txt = "  ".join(f"{d:+.3f}[{l:+.3f},{h:+.3f}]{'*' if h < 0 or l > 0 else ' '}" for d, l, h, _ in per)
            ds = [d for d, _, _, _ in per]
            print(f"  {cond:15s} {b:10s} {txt}   mean {fmt(np.mean(ds), np.std(ds, ddof=1) if len(ds) > 1 else 0, len(ds))}"
                  f"  n_pairs={per[0][3]}")

    print("\n== Exposure contrast at p=.5 (seen_human − seen_llm), per seed")
    for cond in CONDS:
        res = results(cond)
        for b in BASES:
            cs = [res[f"{b}_none_p0.5_s{s}"]["exposure_contrast"] for s in a.seeds
                  if "exposure_contrast" in res.get(f"{b}_none_p0.5_s{s}", {})]
            if cs:
                print(f"  {cond:15s} {b:10s} " + "  ".join(f"{c[0]:+.3f}[{c[1]:+.3f},{c[2]:+.3f}]" for c in cs))

    print("\n== Xion-style control: LLM- vs human-version positives, unseen pairs (per seed)")
    for cond in CONDS:
        for b in BASES:
            out = []
            for s in a.seeds:
                l_, h_ = pairs(cond, f"{b}_xion_llm_s{s}"), pairs(cond, f"{b}_xion_human_s{s}")
                if l_ and h_:
                    d, lo, hi, n = paired_diff(l_, h_, "unseen")
                    out.append(f"{d:+.3f}[{lo:+.3f},{hi:+.3f}]{'*' if hi < 0 or lo > 0 else ' '} n={n}")
            if out:
                print(f"  {cond:15s} {b:10s} " + "  ".join(out))

    print("\n== Effectiveness: nDCG@10 (human corpus), mean over seeds, p = 0 .25 .5 .75 1")
    for cond in CONDS:
        res = results(cond)
        for b in BASES:
            cells = []
            for p in SHARES:
                v = [res[f"{b}_none_p{p:g}_s{s}"]["ndcg@10_human_corpus"] for s in a.seeds
                     if f"{b}_none_p{p:g}_s{s}" in res]
                cells.append(f"{np.mean(v):.3f}" if v else "  -  ")
            print(f"  {cond:15s} {b:10s} " + " ".join(cells))
