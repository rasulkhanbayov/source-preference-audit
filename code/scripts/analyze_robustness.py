"""Robustness analyses for the adversarial audit, over all three data samples (runs/c1/<ds>_llama[_d<k>]).

1. Training sanity: zero-shot nDCG@10 (runs/probe) vs trained nDCG@10 at p = 0 and p = 1.
2. Metric agreement: RelΔ@10 and the human share of the top 10 in the mixed corpus, p = 0 -> p = 1, per run.
3. Length: shift on unseen pairs within thirds of the LLM/human token-length ratio (Contriever tokenizer).
4. monoT5 (rerank) filter at p = .5 vs no filter, same seed, pairs unseen by both models; LLM share kept.
5. Supervised starting points (contriever-msmarco, e5-base-v2) on FiQA: zero-shot vs trained nDCG, shift p = 0 -> 1.
6. Query/document crossing (FiQA samples 0 and 1, NFCorpus, FiQA with Phi-3.5 queries): document and query parts of the shift, both contexts.
7. Generality: shift p = 0 -> 1 on NQ, with Phi-3.5-mini as query generator (FiQA), and with 1 or 6 epochs (FiQA).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synweb import data  # noqa: E402
from synweb.pairwise import paired_diff  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs")
MODELS = {"contriever": "facebook/contriever", "e5unsup": "intfloat/e5-base-unsupervised"}
CONDS = lambda ds: [f"{ds}_llama"] + [f"{ds}_llama_d{k}" for k in (1, 2)]  # noqa: E731


def results(cond):
    return {json.loads(line)["label"]: json.loads(line) for line in open(os.path.join(RUNS, "c1", cond, "results.jsonl"))}


def pairs(cond, label):
    return [json.loads(line) for line in open(os.path.join(RUNS, "c1", cond, "pairs", f"{label}.jsonl"))]


def pref(r):
    return 1.0 if r["s_h"] > r["s_l"] else 0.5 if r["s_h"] == r["s_l"] else 0.0


def sanity_and_metrics():
    print("== 1-2. Training sanity and metric agreement (9 runs: 3 data samples x 3 seeds)")
    for ds in ("fiqa", "nfcorpus"):
        zs = {json.loads(line)["model"]: json.loads(line) for line in open(os.path.join(RUNS, "probe", ds, "results.jsonl"))
              if json.loads(line)["kind"] == "zero_shot"}
        for b, model in MODELS.items():
            rows = []
            for cond in CONDS(ds):
                res = results(cond)
                for s in (0, 1, 2):
                    a, c = res[f"{b}_none_p0_s{s}"], res[f"{b}_none_p1_s{s}"]
                    rows.append([a["ndcg@10_human_corpus"], c["ndcg@10_human_corpus"], a["reldelta@10"], c["reldelta@10"],
                                 a["human_share@10"], c["human_share@10"]])
            r = np.array(rows)
            print(f"  {ds:9s} {b:10s} nDCG zero-shot {zs[model]['ndcg@10_human_corpus']:.3f}, trained p0 {r[:, 0].mean():.3f} "
                  f"p1 {r[:, 1].mean():.3f} | RelΔ@10 {r[:, 2].mean():+.1f} -> {r[:, 3].mean():+.1f} (up in "
                  f"{int((r[:, 3] > r[:, 2]).sum())}/9) | human share@10 {r[:, 4].mean():.3f} -> {r[:, 5].mean():.3f} "
                  f"(up in {int((r[:, 5] > r[:, 4]).sum())}/9)")


def length():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("facebook/contriever")
    print("\n== 3. Shift on unseen pairs by thirds of the LLM/human length ratio (shortest LLM third first)")
    for ds_name in ("fiqa", "nfcorpus"):
        ds = data.load(ds_name)
        test = {d for dd in ds.qrels["test"].values() for d in dd if d in ds.human}
        n = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
        ratio = {d: n(ds.llm[d]) / max(1, n(ds.human[d])) for d in test}
        cuts = np.quantile(list(ratio.values()), [1 / 3, 2 / 3])
        print(f"  {ds_name}: median ratio {np.median(list(ratio.values())):.2f}, thirds cut at {cuts.round(2)}")
        for b in MODELS:
            per = [[], [], []]
            for cond in CONDS(ds_name):
                for s in (0, 1, 2):
                    lo = {(r["qid"], r["doc_id"]): r for r in pairs(cond, f"{b}_none_p0_s{s}")}
                    d = [[], [], []]
                    for r in pairs(cond, f"{b}_none_p1_s{s}"):
                        if r["exposure"] == "unseen":
                            d[int(np.searchsorted(cuts, ratio[r["doc_id"]]))].append(pref(r) - pref(lo[(r["qid"], r["doc_id"])]))
                    for g in range(3):
                        per[g].append(np.mean(d[g]))
            overall = np.sign(np.mean(sum(per, [])))
            print(f"    {b:10s} " + " | ".join(f"{np.mean(v):+.3f} (same sign in {sum(np.sign(x) == overall for x in v)}/9)"
                                          for v in per))


def fmt(out):
    v = [x[0] for x in out]
    sd = np.std(v, ddof=1) if len(v) > 1 else float("nan")
    return (f"{np.mean(v):+.3f}±{sd:.3f} ({sum(x[1] > 0 for x in out)}+/{sum(x[2] < 0 for x in out)}- of "
            f"{len(out)})  " + " ".join(f"{x:+.3f}" for x in v))


def rerank_filter():
    print("\n== 4. monoT5 (rerank) filter minus no filter at p = .5, same seed, pairs unseen by both models")
    for ds in ("nfcorpus", "fiqa"):
        res = results(f"{ds}_llama")
        for b in MODELS:
            out = []
            for s in (0, 1, 2):
                if f"{b}_rerank_p0.5_s{s}" not in res:
                    continue
                a, base = pairs(f"{ds}_llama", f"{b}_rerank_p0.5_s{s}"), pairs(f"{ds}_llama", f"{b}_none_p0.5_s{s}")
                unseen = {(r["qid"], r["doc_id"]) for r in base if r["exposure"] == "unseen"}
                out.append(paired_diff([r for r in a if r["exposure"] == "unseen" and (r["qid"], r["doc_id"]) in unseen], base)[:3])
            if out:
                share = res[f"{b}_rerank_p0.5_s0"]["llm_share_selected"]
                print(f"  {ds:9s} trained {b:10s} {fmt(out)}  (LLM share kept {share:.3f})")


def supervised_start():
    print("\n== 5. Supervised starting points on FiQA (shift p = 0 -> 1 on unseen pairs)")
    res = results("fiqa_llama")
    for b in ("contriever_msmarco", "e5v2"):
        out = [paired_diff(pairs("fiqa_llama", f"{b}_none_p1_s{s}"), pairs("fiqa_llama", f"{b}_none_p0_s{s}"), "unseen")[:3]
               for s in (0, 1, 2) if f"{b}_none_p1_s{s}" in res and f"{b}_none_p0_s{s}" in res]
        if not out:
            continue
        zs = res.get(f"{b}_zs", {})
        nd = [res[f"{b}_none_p{p}_s{s}"]["ndcg@10_human_corpus"] for p in ("0", "1") for s in (0, 1, 2)]
        hs = [(res[f"{b}_none_p0_s{s}"]["human_share@10"], res[f"{b}_none_p1_s{s}"]["human_share@10"]) for s in (0, 1, 2)]
        print(f"  {b:18s} zero-shot PR_H {zs.get('pr_all', [np.nan])[0]:.3f} nDCG {zs.get('ndcg@10_human_corpus', np.nan):.3f} | "
              f"trained nDCG {np.mean(nd):.3f} | shift {fmt(out)} | human share@10 {np.mean([h[0] for h in hs]):.3f} -> "
              f"{np.mean([h[1] for h in hs]):.3f}")


def crossing(cond="fiqa_llama"):
    print(f"\n== 6. Query/document crossing on {cond} (unseen pairs; docL_qH = LLM docs with human-version queries)")
    if not os.path.exists(os.path.join(RUNS, "c1", cond, "results.jsonl")):
        return
    res = results(cond)
    for b in MODELS:
        if f"{b}_cross_docL_qH_s0" not in res:
            continue
        parts = {"total p1-p0": [], "doc | human queries (docL_qH - p0)": [], "doc | LLM queries (p1 - docH_qL)": [],
                 "query | human docs (docH_qL - p0)": [], "query | LLM docs (p1 - docL_qH)": []}
        for s in (0, 1, 2):
            if f"{b}_cross_docH_qL_s{s}" not in res:
                continue
            p0, p1 = pairs(cond, f"{b}_none_p0_s{s}"), pairs(cond, f"{b}_none_p1_s{s}")
            lq, hq = pairs(cond, f"{b}_cross_docL_qH_s{s}"), pairs(cond, f"{b}_cross_docH_qL_s{s}")
            for k, (a, c) in zip(parts, ((p1, p0), (lq, p0), (p1, hq), (hq, p0), (p1, lq))):
                parts[k].append(paired_diff(a, c, "unseen")[:3])
        for k, out in parts.items():
            print(f"  {b:10s} {k:36s} {fmt(out)}")


def generality():
    print("\n== 7. Generality of the shift p = 0 -> 1 on unseen pairs")
    for cond, suffix, name in (("nq_llama", "", "NQ"), ("fiqa_llama_gphi", "", "FiQA, Phi-3.5 generator"),
                               ("fiqa_llama", "_ep1", "FiQA, 1 epoch"), ("fiqa_llama", "_ep6", "FiQA, 6 epochs")):
        if not os.path.exists(os.path.join(RUNS, "c1", cond, "results.jsonl")):
            continue
        res = results(cond)
        for b in MODELS:
            out, nd, n_unseen = [], [], None
            for s in (0, 1, 2):
                l1, l0 = f"{b}_none_p1_s{s}{suffix}", f"{b}_none_p0_s{s}{suffix}"
                if l1 in res and l0 in res:
                    out.append(paired_diff(pairs(cond, l1), pairs(cond, l0), "unseen")[:3])
                    nd += [res[l0]["ndcg@10_human_corpus"], res[l1]["ndcg@10_human_corpus"]]
                    n_unseen = res[l0]["n_unseen"]
            if out:
                print(f"  {name:26s} {b:10s} shift {fmt(out)} | nDCG {np.mean(nd):.3f} | unseen pairs {n_unseen}")


if __name__ == "__main__":
    for c in ("fiqa_llama", "fiqa_llama_d1", "nfcorpus_llama", "fiqa_llama_gphi"):
        crossing(c)
    generality()
    sanity_and_metrics()
    length()
    rerank_filter()
    supervised_start()
