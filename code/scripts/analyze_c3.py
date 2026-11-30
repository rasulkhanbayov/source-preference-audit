"""Paired tests for the C3 pilots (runs/c3/<dataset>/pairs_<label>.jsonl).

All differences are PR_H(a) − PR_H(b) on the same test pairs with a query-clustered bootstrap 95% CI.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synweb.pairwise import paired_diff  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "c3")


def load(ds, label):
    path = os.path.join(RUNS, ds, f"pairs_{label}.jsonl")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else None


def show(name, a, b, stratum=None):
    if a is None or b is None:
        print(f"  {name:60s} (missing)")
        return
    d, lo, hi, n = paired_diff(a, b, stratum)
    sig = "*" if lo > 0 or hi < 0 else " "
    print(f"  {name:60s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}] {sig} n={n}")


def results(ds):
    path = os.path.join(RUNS, ds, "results.jsonl")
    return {json.loads(line)["label"]: json.loads(line) for line in open(path)} if os.path.exists(path) else {}


if __name__ == "__main__":
    for ds in ("nfcorpus", "fiqa"):
        res = results(ds)
        L = lambda label: load(ds, label)
        print(f"\n=== {ds}")
        print(" P1 style: PR_H shift on UNSEEN docs as LLM share grows (same pairs, different models)")
        show("p=1 vs p=0 (unseen)", L("p1_p1_none_s0"), L("p1_p0_none_s0"), "unseen")
        show("p=.5 vs p=0 (unseen)", L("p1_p0.5_none_s0"), L("p1_p0_none_s0"), "unseen")
        show("seed noise: p=.5 s1 vs s0 (unseen)", L("p1_p0.5_none_s1"), L("p1_p0.5_none_s0"), "unseen")
        print(" P1 exposure: within-model contrast seen_human − seen_llm at p=.5")
        for lab in ("p1_p0.5_none_s0", "p1_p0.5_none_s1"):
            if lab in res and "exposure_contrast" in res[lab]:
                c = res[lab]["exposure_contrast"]
                print(f"  {lab:60s} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] n_seenH={res[lab]['n_seen_human']} "
                      f"n_seenL={res[lab]['n_seen_llm']}")
        print(" P1 Xion-style: LLM-version vs human-version positives (human train queries)")
        show("all pairs", L("p1_xion_llm"), L("p1_xion_human"))
        show("unseen pairs only", L("p1_xion_llm"), L("p1_xion_human"), "unseen")
        print(" P2 circular verification: round-trip filter vs no filter at p=.5 (all pairs)")
        for f in ("bm25", "contriever", "e5unsup"):
            show(f"rt_{f} − none", L(f"p2_rt_{f}"), L("p1_p0.5_none_s0"))
        show("rt_bm25 − rt_e5unsup (filter-bias spread)", L("p2_rt_bm25"), L("p2_rt_e5unsup"))
        print(" P2 order: filter model zero-shot PR_H vs trained-after-filter PR_H")
        for f in ("bm25", "contriever", "e5unsup"):
            z, t = res.get(f"zs_{f}"), res.get(f"p2_rt_{f}")
            if z and t:
                print(f"  {f:12s} filter PR_H {z['pr_all'][0]:.3f}   trained PR_H {t['pr_all'][0]:.3f}   "
                      f"nDCG {t.get('ndcg@10_human_corpus', float('nan')):.3f}   kept rt@1 {t.get('filter_rt1', 0):.2f}")
        print(" nDCG@10 (human corpus)")
        for lab, r in res.items():
            if "ndcg@10_human_corpus" in r:
                print(f"  {lab:20s} {r['ndcg@10_human_corpus']:.3f}")
