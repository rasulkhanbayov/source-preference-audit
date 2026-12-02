"""Dose-response: share p of LLM-written docs in the generation pool -> retriever source bias.

For each p, every pool doc is in its LLM version with prob p (nested across p: same RNG stream), queries are
generated from the chosen versions, then N pairs are selected by a curation method and a retriever is trained.

Stages: gen, twins, score, train  (each resumes from existing outputs)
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
from synweb import data  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs")
POOL = {"scifact": 6000, "fiqa": 20000, "nfcorpus": 6000, "nq": 20000}
SHARES = [0.0, 0.25, 0.5, 0.75, 1.0]
METHODS = ["none", "rerank", "roundtrip", "twin_oracle", "twin"]
# method -> (training mode, twin source). twin/twin_oracle are the first TWIN version (twin as extra positive).
TWIN_METHODS = {"twin": ("twin_inv", "phi"), "twin_oracle": ("twin_inv", "oracle"),
                "twin_pen": ("twin_pen", "phi"), "twin_pen_oracle": ("twin_pen", "oracle"),
                "twin_emb": ("twin_emb", "phi"), "twin_emb_oracle": ("twin_emb", "oracle"),
                "twin_pen_nat": ("twin_pen", "nat")}
LAM_MODES = ("twin_pen", "twin_emb")
BASE = "facebook/contriever"


def ddir(ds):
    p = os.path.join(RUNS, "dose", ds)
    os.makedirs(p, exist_ok=True)
    return p


def gen_path(ds, p):
    return os.path.join(ddir(ds), f"gen_p{int(p * 100):03d}.jsonl")


def stage_gen(args):
    from synweb.generate import generate_queries, sample_docs
    ds = data.load(args.dataset)
    # Reuse pilot generations (same sampler and seed) for p=0 and p=0.5.
    for p, tag in ((0.0, "human"), (0.5, "mixed50")):
        src = os.path.join(RUNS, "pilot", args.dataset, f"gen_{tag}.jsonl")
        if os.path.exists(src) and not os.path.exists(gen_path(args.dataset, p)):
            shutil.copy(src, gen_path(args.dataset, p))
    todo = [p for p in SHARES if not os.path.exists(gen_path(args.dataset, p))]
    for p in todo:
        source = "human" if p == 0 else "llm" if p == 1 else "mixed"
        docs = sample_docs(ds, POOL[args.dataset], source=source, llm_share=p, seed=0)
        t = time.time()
        rows = generate_queries(docs, seed=0)
        print(f"[gen] p={p}: {len(rows)} queries in {time.time() - t:.0f}s", flush=True)
        data.write_jsonl(gen_path(args.dataset, p), rows)


def fixed_subset(rows, n, seed=0):
    """Same doc ids for every p (rows of each gen file are aligned by doc order)."""
    ids = sorted({r["doc_id"] for r in rows})
    random.Random(seed).shuffle(ids)
    return set(ids[:n])


def pool_size(args):
    return len(data.read_jsonl(gen_path(args.dataset, 0.0)))


def stage_twins(args):
    from synweb.twins import make_twins
    path = os.path.join(ddir(args.dataset), "twins.jsonl")
    have = {(r["doc_id"], r["is_human"]) for r in data.read_jsonl(path)} if os.path.exists(path) else set()
    ds = data.load(args.dataset)
    n = pool_size(args) // 2
    need = set()
    for p in SHARES:
        rows = data.read_jsonl(gen_path(args.dataset, p))
        keep = fixed_subset(rows, n)
        need |= {(r["doc_id"], r["pos_is_human"]) for r in rows if r["doc_id"] in keep}
    need = sorted(need - have)
    if not need:
        return
    texts = [ds.human[d] if h else ds.llm[d] for d, h in need]
    t = time.time()
    twins = make_twins(texts)
    print(f"[twins] {len(need)} rewrites in {time.time() - t:.0f}s", flush=True)
    with open(path, "a") as f:
        for (d, h), tw in zip(need, twins):
            f.write(json.dumps({"doc_id": d, "is_human": h, "twin": tw}) + "\n")


def stage_score(args):
    from synweb.encoder import Encoder
    from synweb.evaluate import search
    from synweb.filters import rerank_scores
    enc = None
    for p in SHARES:
        path = gen_path(args.dataset, p)
        rows = data.read_jsonl(path)
        changed = False
        if "rerank" not in rows[0]:
            s = rerank_scores([(r["query"], r["pos"]) for r in rows])
            for r, v in zip(rows, s):
                r["rerank"] = float(v)
            changed = True
        if "rt_rank" not in rows[0]:
            # Round-trip over the corpus the generator saw (chosen versions of the pool docs).
            enc = enc or Encoder(BASE)
            keys = [r["doc_id"] for r in rows]
            d_emb = enc.encode_docs([r["pos"] for r in rows])
            q_emb = enc.encode_queries([r["query"] for r in rows])
            _, idx = search(q_emb, d_emb, 100)
            for i, r in enumerate(rows):
                hits = list(idx[i])
                r["rt_rank"] = hits.index(i) if i in hits else 100
            changed = True
        if changed:
            data.write_jsonl(path, rows)
            print(f"[score] p={p} rerank mean {np.mean([r['rerank'] for r in rows]):.3f}, "
                  f"rt@1 {np.mean([r['rt_rank'] == 0 for r in rows]):.3f}", flush=True)


def load_nat_twins(name, family="smol"):
    """Natural-prompt twins (scripts/mf.py) of both the human and the Llama-2 version of each doc."""
    import mf
    out = {(d, True): t for d, t in mf.load_rw(name, family, "human").items()}
    out.update({(d, False): t for d, t in mf.load_rw(name, family, "llm").items()})
    return out


nat_twins = {}


def select(rows, method, n, twins, ds, seed=0):
    rng = random.Random(seed)
    if method == "none" or method in TWIN_METHODS:
        keep = fixed_subset(rows, n)
        sel = [r for r in rows if r["doc_id"] in keep]
    elif method == "rerank":
        sel = sorted(rows, key=lambda r: -r["rerank"])[:n]
    elif method == "roundtrip":
        sel = sorted(rows, key=lambda r: (r["rt_rank"], rng.random()))[:n]
    else:
        raise ValueError(method)
    ex = []
    for r in sel:
        e = {"query": r["query"], "pos": r["pos"], "pos_is_human": r["pos_is_human"]}
        source = TWIN_METHODS.get(method, (None, None))[1]
        if source == "oracle":
            e["twin"] = ds.llm[r["doc_id"]] if r["pos_is_human"] else ds.human[r["doc_id"]]
        elif source in ("phi", "nat"):
            tw = (nat_twins if source == "nat" else twins).get((r["doc_id"], r["pos_is_human"]))
            if not tw:
                continue
            e["twin"] = tw
        ex.append(e)
    return ex


def proj_direction(enc, rows, n, twins, ds, max_pairs=2000):
    """TWIN-proj: label-free style direction from (doc, Phi twin) pairs of the training pool."""
    from synweb.evaluate import twin_direction
    keep = fixed_subset(rows, n)
    pairs = [(r["pos"], twins[(r["doc_id"], r["pos_is_human"])]) for r in rows
             if r["doc_id"] in keep and twins.get((r["doc_id"], r["pos_is_human"]))]
    pairs = random.Random(0).sample(pairs, min(max_pairs, len(pairs)))
    return twin_direction(enc, [a for a, _ in pairs], [b for _, b in pairs])


def stage_train(args):
    ds = data.load(args.dataset)
    if any(TWIN_METHODS.get(m, (0, 0))[1] == "nat" for m in args.methods):
        nat_twins.update(load_nat_twins(args.dataset))
    res = os.path.join(ddir(args.dataset), f"results{'_' + args.tag if args.tag else ''}.jsonl")
    done = {(r["p"], r["method"], r["seed"]) for r in data.read_jsonl(res)} if os.path.exists(res) else set()
    tw_path = os.path.join(ddir(args.dataset), "twins.jsonl")
    twins = {(r["doc_id"], r["is_human"]): r["twin"] for r in data.read_jsonl(tw_path)} if os.path.exists(tw_path) else {}
    n = pool_size(args) // 2
    shares = args.shares or SHARES
    for seed in args.seeds:
        for p in shares:
            rows = data.read_jsonl(gen_path(args.dataset, p))
            for method in args.methods:
                mode = TWIN_METHODS.get(method, ("none",))[0]
                lams = args.lams if mode in LAM_MODES else [args.lam]
                for lam in lams:
                    label = f"{method}:{lam:g}" if mode in LAM_MODES else method
                    if (p, label, seed) in done or (TWIN_METHODS.get(method, (0, 0))[1] == "phi" and not twins):
                        continue
                    run_one(ds, rows, p, method, label, mode, lam, seed, n, twins, res)


def run_one(ds, rows, p, method, label, mode, lam, seed, n, twins, res):
    from synweb.encoder import Encoder
    from synweb.evaluate import evaluate
    from synweb.train import train
    ex = select(rows, method, n, twins, ds, seed=0)
    enc = Encoder(BASE)
    t = time.time()
    train(enc, ex, mode=mode, lam=lam, seed=seed)
    directions = {"proj": proj_direction(enc, rows, n, twins, ds)} if twins else None
    row = {"p": p, "method": label, "seed": seed, "lam": lam, "n_train": len(ex),
           "llm_share_selected": float(np.mean([not e["pos_is_human"] for e in ex])),
           "train_s": round(time.time() - t), **evaluate(enc, ds, splits=("test", "dev"), directions=directions)}
    with open(res, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("p", "method", "seed", "n_train", "llm_share_selected",
                                           "ndcg@10_human_corpus", "reldelta@10", "human_share@10")}),
          flush=True)
    del enc
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "twins", "score", "train"])
    ap.add_argument("--dataset", default="fiqa")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--lams", type=float, nargs="+", default=[1.0], help="lambda grid for twin_pen methods")
    ap.add_argument("--shares", type=float, nargs="+", default=None)
    ap.add_argument("--tag", default="", help="separate results file, e.g. 'select' for the dev-set selection sweep")
    args = ap.parse_args()
    {"gen": stage_gen, "twins": stage_twins, "score": stage_score, "train": stage_train}[args.stage](args)
