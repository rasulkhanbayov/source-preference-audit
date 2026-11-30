"""C3 pilots, on the pairwise source-preference metric (synweb/pairwise.py).

P1 (style vs exposure): Contriever trained on synthetic queries at LLM share p ∈ {0, .5, 1} (method none); test pairs
    split by training exposure. Plus a Xion & Nejdl-style condition: fine-tune on the dataset's train qrels with
    LLM-version positives vs human-version positives.
P2 (circular verification): at p = .5, round-trip filtering done by different filter models (BM25, Contriever-unsup,
    E5-unsup); does the trained retriever inherit the filter model's own source preference?

Usage: python pilot_c3.py --dataset nfcorpus [--zero_shot] [--p1] [--p2]
Outputs: runs/c3/<dataset>/{pairs_<label>.jsonl, results.jsonl, rt_<filter>.json}
"""
import argparse
import gc
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import dose  # noqa: E402
from synweb import data  # noqa: E402
from synweb.bm25 import BM25  # noqa: E402
from synweb.encoder import Encoder  # noqa: E402
from synweb.evaluate import evaluate, search  # noqa: E402
from synweb.pairwise import pair_records, summarize  # noqa: E402
from synweb.train import train  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "c3")
FILTERS = {"contriever": "facebook/contriever", "e5unsup": "intfloat/e5-base-unsupervised", "bm25": None}


def odir(ds):
    p = os.path.join(RUNS, ds)
    os.makedirs(p, exist_ok=True)
    return p


def dense_scorer(enc):
    def fn(qs, docs):
        return np.einsum("ij,ij->i", enc.encode_queries(qs), enc.encode_docs(docs))
    return fn


def exposure_from(examples):
    exp = {}
    for e in examples:
        exp.setdefault(e["doc_id"], set()).add("h" if e["pos_is_human"] else "l")
    return exp


def record(ds, label, recs, extra, res_path, enc=None):
    with open(os.path.join(odir(ds.name), f"pairs_{label}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    row = {"label": label, **extra, **summarize(recs)}
    if enc is not None:
        ev = evaluate(enc, ds, splits=("test",))
        row.update({k: ev[k] for k in ("ndcg@10_human_corpus", "reldelta@10", "human_share@10")})
    with open(res_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) if not isinstance(v, (list, tuple)) else
                      [round(x, 3) for x in v] for k, v in row.items()
                      if k in ("label", "pr_all", "pr_unseen", "pr_seen_human", "pr_seen_llm", "exposure_contrast",
                               "n_unseen", "n_seen_human", "n_seen_llm", "ndcg@10_human_corpus", "reldelta@10")}),
          flush=True)


def train_and_record(ds, label, examples, res_path, seed=0, extra=None):
    # Keep doc ids on the examples for exposure bookkeeping.
    enc = Encoder(dose.BASE)
    t = time.time()
    train(enc, [{"query": e["query"], "pos": e["pos"], "pos_is_human": e["pos_is_human"]} for e in examples],
          mode="none", seed=seed)
    recs = pair_records(dense_scorer(enc), ds, exposure=exposure_from(examples))
    record(ds, label, recs, {"seed": seed, "n_train": len(examples), "train_s": round(time.time() - t),
                             "llm_share_selected": float(np.mean([not e["pos_is_human"] for e in examples])),
                             **(extra or {})}, res_path, enc)
    del enc
    gc.collect()
    torch.cuda.empty_cache()


def with_ids(rows, sel_rows):
    return [{"query": r["query"], "pos": r["pos"], "pos_is_human": r["pos_is_human"], "doc_id": r["doc_id"]}
            for r in sel_rows]


def roundtrip_ranks(ds_name, rows, filt):
    """Rank of each pair's own doc among the generation pool (the chosen versions) under a filter model."""
    path = os.path.join(odir(ds_name), f"rt_{filt}_p{int(rows[0].get('_p', 50))}.json")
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
        gc.collect()
        torch.cuda.empty_cache()
    json.dump(ranks, open(path, "w"))
    return ranks


def main(a):
    ds = data.load(a.dataset)
    ds.name = a.dataset
    res_path = os.path.join(odir(a.dataset), "results.jsonl")
    done = {json.loads(line)["label"] for line in open(res_path)} if os.path.exists(res_path) else set()

    if a.zero_shot:  # the filter models' own source preference
        for name, model in FILTERS.items():
            label = f"zs_{name}"
            if label in done:
                continue
            if model is None:
                m = BM25(list(ds.human.values()))
                recs = pair_records(m.score_pairs, ds)
                record(ds, label, recs, {"kind": "zero_shot"}, res_path)
            else:
                enc = Encoder(model)
                record(ds, label, pair_records(dense_scorer(enc), ds), {"kind": "zero_shot"}, res_path, enc)
                del enc
                gc.collect()
                torch.cuda.empty_cache()

    args = argparse.Namespace(dataset=a.dataset)
    n = dose.pool_size(args) // 2
    if a.p1:
        runs = [(p, 0) for p in (0.0, 0.5, 1.0)] + ([(0.5, 1)] if a.dataset == "fiqa" else [])
        for p, seed in runs:
            label = f"p1_p{p:g}_none_s{seed}"
            if label in done:
                continue
            rows = data.read_jsonl(dose.gen_path(a.dataset, p))
            keep = dose.fixed_subset(rows, n)
            train_and_record(ds, label, with_ids(rows, [r for r in rows if r["doc_id"] in keep]), res_path, seed,
                             {"kind": "p1", "p": p, "method": "none"})
        if "train" in ds.qrels:  # Xion & Nejdl-style: human train queries, positives in one version
            for version in ("llm", "human"):
                label = f"p1_xion_{version}"
                if label in done:
                    continue
                ex = [{"query": ds.queries[q], "pos": (ds.llm if version == "llm" else ds.human)[d],
                       "pos_is_human": version == "human", "doc_id": d}
                      for q, dd in ds.qrels["train"].items() if q in ds.queries for d in dd if d in ds.human]
                train_and_record(ds, label, ex, res_path, 0, {"kind": "p1_xion", "version": version})

    if a.p2:
        p = 0.5
        rows = data.read_jsonl(dose.gen_path(a.dataset, p))
        for r in rows:
            r["_p"] = 50
        for filt in FILTERS:
            label = f"p2_rt_{filt}"
            if label in done:
                continue
            ranks = roundtrip_ranks(a.dataset, rows, filt)
            rng = random.Random(0)
            order = sorted(range(len(rows)), key=lambda i: (ranks[i], rng.random()))[:n]
            sel = [rows[i] for i in order]
            train_and_record(ds, label, with_ids(rows, sel), res_path, 0,
                             {"kind": "p2", "p": p, "filter": filt,
                              "filter_rt1": float(np.mean([ranks[i] == 0 for i in order]))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nfcorpus")
    ap.add_argument("--zero_shot", action="store_true")
    ap.add_argument("--p1", action="store_true")
    ap.add_argument("--p2", action="store_true")
    main(ap.parse_args())
