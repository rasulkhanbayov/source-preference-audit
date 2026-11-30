"""Analysis of E1/E2 (data-sampling replication) and E4 (round-trip filters at p = 0 and p = 1).

E1/E2: for data seeds 0 (released pools, runs/c1/<ds>_llama) and 1, 2 (runs/c1/<ds>_llama_d<k>), per training seed:
  shift  PR_H(p=1) - PR_H(p=0) on unseen pairs, with query-bootstrap CI
  C      raw exposure contrast at p = .5
  C*     placebo-corrected exposure contrast (synweb.pairwise.corrected_exposure)
E4: round-trip filter minus no filter at p = 0 and p = 1, same seed, on test pairs unseen by both models.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synweb.pairwise import corrected_exposure, paired_diff  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "c1")
SEEDS = (0, 1, 2)


def pairs(cond, label):
    path = os.path.join(RUNS, cond, "pairs", f"{label}.jsonl")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else None


def results(cond):
    path = os.path.join(RUNS, cond, "results.jsonl")
    return {json.loads(line)["label"]: json.loads(line) for line in open(path)} if os.path.exists(path) else {}


def sign_count(cis):
    return f"{sum(lo > 0 for _, lo, hi in cis)}+/{sum(hi < 0 for _, lo, hi in cis)}-"


def fmt(cis):
    v = [x[0] for x in cis]
    sd = np.std(v, ddof=1) if len(v) > 1 else float("nan")
    return f"{np.mean(v):+.3f}±{sd:.3f} ({sign_count(cis)} of {len(v)})  " + " ".join(f"{x:+.3f}" for x in v)


def e1():
    print("== E1/E2: data-sampling replication")
    for ds in ("nfcorpus", "fiqa"):
        for b in ("contriever", "e5unsup"):
            pooled_shift = []
            for k in (0, 1, 2):
                cond = f"{ds}_llama" + (f"_d{k}" if k else "")
                shift, cstar = [], []
                res = results(cond)
                raw = [res[f"{b}_none_p0.5_s{s}"]["exposure_contrast"] for s in SEEDS if f"{b}_none_p0.5_s{s}" in res]
                for s in SEEDS:
                    hi, lo, half = (pairs(cond, f"{b}_none_p{p}_s{s}") for p in ("1", "0", "0.5"))
                    if hi and lo:
                        shift.append(paired_diff(hi, lo, "unseen")[:3])
                    if half and hi and lo:
                        cstar.append(corrected_exposure(half, lo, hi))
                if not shift:
                    print(f"  {ds:9s} {b:10s} d{k}: no runs yet")
                    continue
                pooled_shift += shift
                print(f"  {ds:9s} {b:10s} d{k}: shift {fmt(shift)}")
                if raw:
                    print(f"  {'':9s} {'':10s}     C raw {fmt(raw)}")
                if cstar:
                    print(f"  {'':9s} {'':10s}     C*    {fmt(cstar)}")
            if pooled_shift:
                print(f"  {ds:9s} {b:10s} all data seeds: shift {fmt(pooled_shift)}")


def e4():
    print("\n== E4: round-trip filter minus no filter, same seed, pairs unseen by both models")
    for ds in ("nfcorpus", "fiqa"):
        cond = f"{ds}_llama"
        for b in ("contriever", "e5unsup"):
            for f in ("contriever", "bm25"):
                line = []
                for p in ("0", "0.5", "1"):
                    out = []
                    for s in SEEDS:
                        a, base = pairs(cond, f"{b}_rt_{f}_p{p}_s{s}"), pairs(cond, f"{b}_none_p{p}_s{s}")
                        if a and base:
                            unseen = {(r["qid"], r["doc_id"]) for r in base if r["exposure"] == "unseen"}
                            a = [r for r in a if r["exposure"] == "unseen" and (r["qid"], r["doc_id"]) in unseen]
                            out.append(paired_diff(a, base)[:3])
                    line.append(f"p={p}: " + (fmt(out).split("  ")[0] if out else "n/a"))
                print(f"  {ds:9s} trained {b:10s} {f:10s} filter  " + " | ".join(line))
    print("  totals over runs (seeds with CI below / above zero), contriever and bm25 filters only:")
    for p in ("0", "0.5", "1"):
        below = above = n = 0
        for ds in ("nfcorpus", "fiqa"):
            for b in ("contriever", "e5unsup"):
                for f in ("contriever", "bm25"):
                    for s in SEEDS:
                        a, base = pairs(f"{ds}_llama", f"{b}_rt_{f}_p{p}_s{s}"), pairs(f"{ds}_llama", f"{b}_none_p{p}_s{s}")
                        if a and base:
                            unseen = {(r["qid"], r["doc_id"]) for r in base if r["exposure"] == "unseen"}
                            a = [r for r in a if r["exposure"] == "unseen" and (r["qid"], r["doc_id"]) in unseen]
                            _, lo, hi, _ = paired_diff(a, base)
                            below, above, n = below + (hi < 0), above + (lo > 0), n + 1
        print(f"    p={p}: {below} below, {above} above, of {n} runs")


if __name__ == "__main__":
    e1()
    e4()
