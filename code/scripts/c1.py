"""C1 full study + P2b role-swap pilot, on the pairwise source-preference metric (synweb/pairwise.py).

Stages:
  gen    generate synthetic queries for a contamination source other than Llama-2 (SmolLM2 rewrites from mf.py)
  train  train retrievers on synthetic queries at LLM share p, optionally round-trip filtered, and record PR_H per
         test pair with exposure strata, plus nDCG@10 / RelΔ@10
  xion   Xion & Nejdl-style control: human train queries with LLM-version vs human-version positives

Contamination sources: llama (Cocktail Llama-2 rewrites) | smol (SmolLM2 natural-prompt rewrites, runs/mf/).
Outputs: runs/c1/<dataset>_<contam>/{gen_pXXX.jsonl, rt_<filter>_pXXX.json, pairs/<label>.jsonl, results.jsonl}
"""
import argparse
import gc
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import dose  # noqa: E402
import mf  # noqa: E402
from synweb import data  # noqa: E402
from synweb.bm25 import BM25  # noqa: E402
from synweb.encoder import Encoder  # noqa: E402
from synweb.evaluate import evaluate, search  # noqa: E402
from synweb.pairwise import pair_records, summarize  # noqa: E402
from synweb.train import train  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "c1")
# name -> (model, Encoder overrides). contriever_cos isolates the similarity function (cosine instead of dot product).
BASES = {"contriever": ("facebook/contriever", {}), "e5unsup": ("intfloat/e5-base-unsupervised", {}),
         "contriever_cos": ("facebook/contriever", {"normalize": True}),
         "simcse": ("princeton-nlp/unsup-simcse-bert-base-uncased", {}),
         # Already-supervised starting points (MS MARCO fine-tuned), to test whether results carry over.
         "contriever_msmarco": ("facebook/contriever-msmarco", {}), "e5v2": ("intfloat/e5-base-v2", {})}
GENERATORS = {"qwen": "Qwen/Qwen2.5-3B-Instruct", "phi": "microsoft/Phi-3.5-mini-instruct"}
FILTERS = {"contriever": "facebook/contriever", "e5unsup": "intfloat/e5-base-unsupervised", "bm25": None}


def odir(a):
    # Data seed k > 0 redraws the pool sample, the version draws u_d, the query sampling seed and the training half.
    # A generator other than Qwen2.5-3B gets its own folder (suffix _g<name>).
    p = os.path.join(RUNS, f"{a.dataset}_{a.contam}" + (f"_d{a.data_seed}" if a.data_seed else "")
                     + (f"_g{a.generator}" if a.generator != "qwen" else ""))
    os.makedirs(os.path.join(p, "pairs"), exist_ok=True)
    return p


def load_ds(a):
    ds = data.load(a.dataset)
    if a.contam == "smol":
        rw = mf.load_rw(a.dataset, "smol")
        keep = [d for d in ds.human if rw.get(d, "").strip()]
        ds.human = {d: ds.human[d] for d in keep}
        ds.llm = {d: rw[d] for d in keep}
    return ds


def gen_path(a, p):
    if a.contam == "llama" and not a.data_seed and a.generator == "qwen":
        return dose.gen_path(a.dataset, p)
    return os.path.join(odir(a), f"gen_p{int(p * 100):03d}.jsonl")


def stage_gen(a):
    from synweb.generate import generate_queries, sample_docs
    ds = load_ds(a)
    for p in a.shares:
        path = gen_path(a, p)
        if os.path.exists(path):
            continue
        reuse = dose.gen_path(a.dataset, 0.0)
        if p == 0 and not a.data_seed and a.generator == "qwen" and path != reuse and os.path.exists(reuse):
            shutil.copy(reuse, path)  # identical to the Llama-2 pool at p=0 (human docs only)
            continue
        source = "human" if p == 0 else "llm" if p == 1 else "mixed"
        docs = sample_docs(ds, dose.POOL[a.dataset], source=source, llm_share=p, seed=a.data_seed)
        t = time.time()
        rows = generate_queries(docs, model=GENERATORS[a.generator], seed=a.data_seed)
        print(f"[gen] {a.dataset}/{a.contam} p={p}: {len(rows)} queries in {time.time() - t:.0f}s", flush=True)
        data.write_jsonl(path, rows)


def dense_scorer(enc):
    return lambda qs, docs: np.einsum("ij,ij->i", enc.encode_queries(qs), enc.encode_docs(docs))


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def roundtrip_ranks(a, rows, p, filt):
    path = os.path.join(odir(a), f"rt_{filt}_p{int(p * 100):03d}.json")
    if os.path.exists(path):
        return json.load(open(path))
    docs, queries = [r["pos"] for r in rows], [r["query"] for r in rows]
    if filt == "bm25":
        m = BM25(docs)
        ranks = []
        for i in range(0, len(rows), 500):
            s = m.score_corpus(queries[i:i + 500])
            own = s[np.arange(s.shape[0]), np.arange(i, i + s.shape[0])]
            ranks += (s > own[:, None]).sum(1).tolist()
    else:
        enc = Encoder(FILTERS[filt])
        _, idx = search(enc.encode_queries(queries), enc.encode_docs(docs), 100)
        ranks = [list(idx[i]).index(i) if i in idx[i] else 100 for i in range(len(rows))]
        del enc
        cleanup()
    json.dump(ranks, open(path, "w"))
    return ranks


def select(a, rows, p, method, n):
    if method == "none":
        keep = dose.fixed_subset(rows, n, seed=a.data_seed)
        return [r for r in rows if r["doc_id"] in keep]
    if method == "rerank":  # InPars-v2 filter: the n pairs with the highest monoT5 relevance probability
        return sorted(rows, key=lambda r: -r["rerank"])[:n]
    filt = method.removeprefix("rt_")
    ranks = roundtrip_ranks(a, rows, p, filt)
    rng = random.Random(0)
    return [rows[i] for i in sorted(range(len(rows)), key=lambda i: (ranks[i], rng.random()))[:n]]


def run(a, ds, label, examples, seed, extra, res_path):
    model, kw = BASES[a.base]
    enc = Encoder(model, **kw)
    t = time.time()
    # Default: three epochs and at least 300 steps. Other epoch counts train exactly that many epochs (no step minimum).
    steps = {} if a.epochs == 3 else {"epochs": a.epochs, "min_steps": 0}
    train(enc, [{k: e[k] for k in ("query", "pos", "pos_is_human")} for e in examples], mode="none", seed=seed, **steps)
    exposure = {}
    for e in examples:
        exposure.setdefault(e["doc_id"], set()).add("h" if e["pos_is_human"] else "l")
    recs = pair_records(dense_scorer(enc), ds, exposure=exposure)
    with open(os.path.join(odir(a), "pairs", f"{label}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    ev = evaluate(enc, ds, splits=("test",))
    row = {"label": label, "base": a.base, "contam": a.contam, "seed": seed, "n_train": len(examples),
           "train_s": round(time.time() - t),
           "llm_share_selected": float(np.mean([not e["pos_is_human"] for e in examples])), **extra,
           **summarize(recs), **{k: ev[k] for k in ("ndcg@10_human_corpus", "reldelta@10", "human_share@10")}}
    with open(res_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("label", "pr_all", "pr_unseen", "ndcg@10_human_corpus") if k in row}),
          flush=True)
    del enc
    cleanup()


def stage_train(a):
    ds = load_ds(a)
    res_path = os.path.join(odir(a), "results.jsonl")
    done = {json.loads(line)["label"] for line in open(res_path)} if os.path.exists(res_path) else set()
    for seed in a.seeds:
        for p in a.shares:
            rows = data.read_jsonl(gen_path(a, p))
            rows = [r for r in rows if r["doc_id"] in ds.human]
            n = len(rows) // 2
            for method in a.methods:
                label = f"{a.base}_{method}_p{p:g}_s{seed}" + (f"_ep{a.epochs}" if a.epochs != 3 else "")
                if label in done:
                    continue
                sel = select(a, rows, p, method, n)
                run(a, ds, label, sel, seed, {"p": p, "method": method}, res_path)


def stage_cross(a):
    """Cross documents and queries on the fixed training half: LLM documents with the queries generated from their human
    versions (cross_docL_qH), and human documents with the queries generated from their LLM versions (cross_docH_qL).
    Together with the p = 0 and p = 1 runs this splits the shift into a document part and a query part."""
    ds = load_ds(a)
    res_path = os.path.join(odir(a), "results.jsonl")
    done = {json.loads(line)["label"] for line in open(res_path)} if os.path.exists(res_path) else set()
    rows = {p: [r for r in data.read_jsonl(gen_path(a, p)) if r["doc_id"] in ds.human] for p in (0.0, 1.0)}
    keep = dose.fixed_subset(rows[0.0], len(rows[0.0]) // 2, seed=a.data_seed)
    assert keep == dose.fixed_subset(rows[1.0], len(rows[1.0]) // 2, seed=a.data_seed)
    by = {p: {r["doc_id"]: r for r in rows[p] if r["doc_id"] in keep} for p in rows}
    ids = sorted(keep)
    conds = {"cross_docL_qH": [{"query": by[0.0][d]["query"], "pos": by[1.0][d]["pos"], "pos_is_human": False,
                                "doc_id": d} for d in ids],
             "cross_docH_qL": [{"query": by[1.0][d]["query"], "pos": by[0.0][d]["pos"], "pos_is_human": True,
                                "doc_id": d} for d in ids]}
    for seed in a.seeds:
        for method, ex in conds.items():
            label = f"{a.base}_{method}_s{seed}"
            if label not in done:
                run(a, ds, label, ex, seed, {"method": method}, res_path)


def stage_zs(a):
    """Zero-shot source preference of the base model (no training)."""
    ds = load_ds(a)
    res_path = os.path.join(odir(a), "results.jsonl")
    done = {json.loads(line)["label"] for line in open(res_path)} if os.path.exists(res_path) else set()
    label = f"{a.base}_zs"
    if label in done:
        return
    model, kw = BASES[a.base]
    enc = Encoder(model, **kw)
    recs = pair_records(dense_scorer(enc), ds)
    with open(os.path.join(odir(a), "pairs", f"{label}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    ev = evaluate(enc, ds, splits=("test",))
    row = {"label": label, "base": a.base, "contam": a.contam, "method": "zero_shot", **summarize(recs),
           **{k: ev[k] for k in ("ndcg@10_human_corpus", "reldelta@10", "human_share@10")}}
    with open(res_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("label", "pr_all", "ndcg@10_human_corpus")}), flush=True)
    del enc
    cleanup()


def stage_xion(a):
    ds = load_ds(a)
    res_path = os.path.join(odir(a), "results.jsonl")
    done = {json.loads(line)["label"] for line in open(res_path)} if os.path.exists(res_path) else set()
    for seed in a.seeds:
        for version in ("llm", "human"):
            label = f"{a.base}_xion_{version}_s{seed}"
            if label in done or "train" not in ds.qrels:
                continue
            ex = [{"query": ds.queries[q], "pos": (ds.llm if version == "llm" else ds.human)[d],
                   "pos_is_human": version == "human", "doc_id": d}
                  for q, dd in ds.qrels["train"].items() if q in ds.queries for d in dd if d in ds.human]
            run(a, ds, label, ex, seed, {"method": f"xion_{version}"}, res_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "train", "xion", "zs", "cross"])
    ap.add_argument("--dataset", default="nfcorpus")
    ap.add_argument("--contam", choices=["llama", "smol"], default="llama")
    ap.add_argument("--base", choices=list(BASES), default="contriever")
    ap.add_argument("--shares", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["none"])
    ap.add_argument("--data_seed", type=int, default=0, help="0 = the released pools; k > 0 = a fresh data sample")
    ap.add_argument("--generator", choices=["qwen", "phi"], default="qwen", help="query generator")
    ap.add_argument("--epochs", type=int, default=3, help="training epochs (3 = default with a 300-step minimum)")
    a = ap.parse_args()
    {"gen": stage_gen, "train": stage_train, "xion": stage_xion, "zs": stage_zs, "cross": stage_cross}[a.stage](a)
