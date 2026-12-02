"""Every value of Tables 1-6 of the paper, recomputed from runs/ (needs the per-pair score files).

One convention for all seed counts: "a/b" = seeds whose 95% query-bootstrap interval lies above / below zero.
Means and standard deviations are over three training seeds.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import make_figures as base  # noqa: E402  (shift cache)
from synweb.pairwise import corrected_exposure, paired_diff  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "c1")
SEEDS = (0, 1, 2)


def results(cond):
    return {json.loads(line)["label"]: json.loads(line) for line in open(os.path.join(RUNS, cond, "results.jsonl"))}


def pairs(cond, label):
    path = os.path.join(RUNS, cond, "pairs", f"{label}.jsonl")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else None


def counts(cis):
    return f"{sum(lo > 0 for _, lo, hi in cis)}/{sum(hi < 0 for _, lo, hi in cis)}"


def ms(v):
    return f"{np.mean(v):+.3f}±{np.std(v, ddof=1):.3f}"


def table1():
    print("== Table 1 (Contriever, seed 0, p = .5)")
    for c in ("fiqa_llama", "nfcorpus_llama", "scifact_llama"):
        r = results(c)["contriever_none_p0.5_s0"]
        print(f"  {c:15s} test pairs {r['n_pairs']} train pairs {r['n_train']} unseen {r['n_unseen']} "
              f"seen H {r.get('n_seen_human', 0)} seen L {r.get('n_seen_llm', 0)} test queries "
              f"{len({x['qid'] for x in pairs(c, 'contriever_none_p0.5_s0')})}")


def table2():
    print("\n== Table 2: shift on unseen pairs p=1 vs p=0 (sample 0), seeds +/-, mean nDCG@10 range over shares")
    cache = base.shifts()
    for c, b in base.CELLS:
        cis = [cache[f"{c}|{b}|{s}"][:3] for s in SEEDS if f"{c}|{b}|{s}" in cache]
        if not cis:
            continue
        r = results(c)
        shares = [p for p in (0, 0.25, 0.5, 0.75, 1) if f"{b}_none_p{p:g}_s0" in r]
        nd = [np.mean([r[f"{b}_none_p{p:g}_s{s}"]["ndcg@10_human_corpus"] for s in SEEDS if f"{b}_none_p{p:g}_s{s}" in r])
              for p in shares]
        print(f"  {c:15s} {b:15s} {ms([x[0] for x in cis])} ({counts(cis)}) nDCG {min(nd):.3f}-{max(nd):.3f} "
              f"over {len(shares)} shares")


def table3():
    print("\n== Table 3: shift per sample of the training data")
    for ds in ("fiqa", "nfcorpus"):
        for b in ("contriever", "e5unsup"):
            cells = []
            for k in (0, 1, 2):
                c = f"{ds}_llama" + (f"_d{k}" if k else "")
                cis = [paired_diff(pairs(c, f"{b}_none_p1_s{s}"), pairs(c, f"{b}_none_p0_s{s}"), "unseen")[:3] for s in SEEDS]
                cells.append(f"{np.mean([x[0] for x in cis]):+.3f} ({counts(cis)})")
            print(f"  {ds:9s} {b:10s} " + " | ".join(cells))


def table_general():
    print("\n== Table 4: shift under other settings (FiQA unless NQ)")
    for name, cond, suffix in (("paper", "fiqa_llama", ""), ("1 epoch", "fiqa_llama", "_ep1"), ("6 epochs", "fiqa_llama", "_ep6"),
                               ("Phi-3.5 queries", "fiqa_llama_gphi", ""), ("NQ", "nq_llama", "")):
        cells = []
        for b in ("contriever", "e5unsup"):
            cis = [paired_diff(pairs(cond, f"{b}_none_p1_s{s}{suffix}"), pairs(cond, f"{b}_none_p0_s{s}{suffix}"), "unseen")[:3]
                   for s in SEEDS]
            cells.append(f"{b} {np.mean([x[0] for x in cis]):+.3f} ({counts(cis)})")
        print(f"  {name:16s} " + " | ".join(cells))


def table4():
    print("\n== Table 5: corrected exposure C* at p=.5; human queries, LLM minus human positives (unseen)")
    for c in ("fiqa_llama", "nfcorpus_llama", "scifact_llama", "nfcorpus_smol", "scifact_smol"):
        for b in ("contriever", "e5unsup"):
            cs = [corrected_exposure(*(pairs(c, f"{b}_none_p{p}_s{s}") for p in ("0.5", "0", "1"))) for s in SEEDS]
            hq = []
            for s in SEEDS:
                a, h = pairs(c, f"{b}_xion_llm_s{s}"), pairs(c, f"{b}_xion_human_s{s}")
                if a and h:
                    d = paired_diff(a, h, "unseen")
                    if d[3]:
                        hq.append(d[:3])
            hq_s = f"{ms([x[0] for x in hq])} ({counts(hq)})" if hq else "none"
            print(f"  {c:15s} {b:10s} C* {ms([x[0] for x in cs])} ({counts(cs)}) | human queries {hq_s}")


def table5():
    print("\n== Table 6: round-trip filter minus no filter, p=.5, same seed, pairs unseen by both models")
    for b in ("contriever", "e5unsup"):
        for ds in ("nfcorpus", "fiqa"):
            cells = []
            for f in ("bm25", "contriever", "e5unsup"):
                cis = []
                for s in SEEDS:
                    a, base_ = pairs(f"{ds}_llama", f"{b}_rt_{f}_p0.5_s{s}"), pairs(f"{ds}_llama", f"{b}_none_p0.5_s{s}")
                    unseen = {(r["qid"], r["doc_id"]) for r in base_ if r["exposure"] == "unseen"}
                    a = [r for r in a if r["exposure"] == "unseen" and (r["qid"], r["doc_id"]) in unseen]
                    cis.append(paired_diff(a, base_)[:3])
                cells.append(f"{np.mean([x[0] for x in cis]):+.3f} ({counts(cis)})")
            print(f"  {b:10s} {ds:9s} " + " | ".join(cells))


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table_general()
    table4()
    table5()
