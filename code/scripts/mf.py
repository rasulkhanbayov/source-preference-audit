"""Multi-family twins: rewrites of the same documents by several (non-Llama) generator families.

Stages:
  gen  --dataset nfcorpus --family qwen [--n_docs 1000]   rewrite human docs with one family
  diag --dataset nfcorpus                                 how well the families' style directions span the
                                                          (held-out) Llama-2 contamination direction, and
                                                          zero-shot bias after projecting that subspace out
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synweb import data  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "mf")
FAMILIES = {
    "phi": "microsoft/Phi-3.5-mini-instruct",
    "qwen": "Qwen/Qwen2.5-3B-Instruct",
    "granite": "ibm-granite/granite-3.1-2b-instruct",
    "smol": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "olmo": "allenai/OLMo-2-0425-1B-Instruct",
}


def mdir(ds):
    p = os.path.join(RUNS, ds)
    os.makedirs(p, exist_ok=True)
    return p


def doc_ids(ds, n):
    """First n docs of a fixed shuffle (n=0: all). Docs relevant to any test query come first, so a probe
    sub-corpus of size n always contains every test-relevant document."""
    ids = sorted(set(ds.human) & set(ds.llm))
    random.Random(0).shuffle(ids)
    if not n:
        return ids
    rel = {d for qd in ds.qrels.get("test", {}).values() for d in qd}
    return ([d for d in ids if d in rel] + [d for d in ids if d not in rel])[:n]


def rw_path(name, family, source="human"):
    """source='human': rewrites of human docs; 'llm': rewrites of the Llama-2 (Cocktail) versions."""
    return os.path.join(mdir(name), f"rw2{'' if source == 'human' else 'llm'}_{family}.jsonl")


def load_rw(name, family, source="human"):
    path = rw_path(name, family, source)
    return {r["doc_id"]: r["text"] for r in data.read_jsonl(path)} if os.path.exists(path) else {}


def stage_gen(args):
    from synweb.twins import REWRITE_PROMPT, make_twins
    ds = data.load(args.dataset)
    have = load_rw(args.dataset, args.family, args.source)
    todo = [d for d in doc_ids(ds, args.n_docs) if d not in have]
    if not todo:
        return
    t = time.time()
    src = ds.human if args.source == "human" else ds.llm
    out = make_twins([src[d] for d in todo], model=FAMILIES[args.family], prompt=REWRITE_PROMPT,
                     temperature=0.7)
    print(f"[gen] {args.family}: {len(todo)} rewrites in {time.time() - t:.0f}s", flush=True)
    with open(rw_path(args.dataset, args.family, args.source), "a") as f:
        for d, txt in zip(todo, out):
            f.write(json.dumps({"doc_id": d, "text": txt}) + "\n")


def bigram_overlap(a, b):
    a, b = a.lower().split(), b.lower().split()
    sa, sb = set(zip(a, a[1:])), set(zip(b, b[1:]))
    return len(sa & sb) / max(1, len(sa))


def unit(v):
    return v / np.linalg.norm(v)


def stage_diag(args):
    from synweb.encoder import Encoder
    from synweb.evaluate import evaluate, style_subspace
    ds = data.load(args.dataset)
    fams = [f for f in FAMILIES if load_rw(args.dataset, f)]
    rws = {f: load_rw(args.dataset, f) for f in fams}
    ids = [d for d in doc_ids(ds, args.n_docs) if all(d in rws[f] and rws[f][d].strip() for f in fams)]
    print(f"[diag] families={fams} docs={len(ids)}", flush=True)
    overlap = {f: float(np.median([bigram_overlap(ds.human[d], rws[f][d]) for d in ids])) for f in fams}
    overlap["llama2_cocktail"] = float(np.median([bigram_overlap(ds.human[d], ds.llm[d]) for d in ids]))
    print("[diag] median bigram overlap with original:", json.dumps(overlap), flush=True)
    out = {"families": fams, "n_docs": len(ids), "bigram_overlap": overlap, "encoders": {}}
    for model in args.encoders:
        enc = Encoder(model)
        e_h = enc.encode_docs([ds.human[d] for d in ids])
        llama = unit((enc.encode_docs([ds.llm[d] for d in ids]) - e_h).mean(0))
        dirs = {f: unit((enc.encode_docs([rws[f][d] for d in ids]) - e_h).mean(0)) for f in fams}
        res = {"cos_to_llama": {f: float(dirs[f] @ llama) for f in fams},
               "pairwise_cos": {f"{a}-{b}": float(dirs[a] @ dirs[b]) for i, a in enumerate(fams) for b in fams[i + 1:]}}
        # Share of the held-out Llama direction captured by the span of the family directions.
        U = style_subspace([dirs[f] for f in fams])
        res["llama_captured_by_span"] = float(np.linalg.norm(U @ llama))
        variants = {"phi": dirs["phi"][None] if "phi" in dirs else None,
                    "all_families": U,
                    "mean_of_families": unit(np.mean([dirs[f] for f in fams], 0))[None],
                    "oracle_llama": llama[None]}
        ev = evaluate(enc, ds, splits=("test",), directions={k: v for k, v in variants.items() if v is not None})
        res["zero_shot"] = {k: {"ndcg@10": ev[(k + "_" if k else "") + "ndcg@10_human_corpus"],
                                "reldelta@10": ev[(k + "_" if k else "") + "reldelta@10"]}
                            for k in [""] + [k for k, v in variants.items() if v is not None]}
        out["encoders"][model] = res
        print(json.dumps({model: res}, indent=1), flush=True)
    with open(os.path.join(mdir(args.dataset), "diag.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "diag"])
    ap.add_argument("--dataset", default="nfcorpus")
    ap.add_argument("--family", choices=list(FAMILIES))
    ap.add_argument("--n_docs", type=int, default=1000, help="0 = all docs")
    ap.add_argument("--source", choices=["human", "llm"], default="human")
    ap.add_argument("--encoders", nargs="+", default=["facebook/contriever", "facebook/contriever-msmarco"])
    a = ap.parse_args()
    {"gen": stage_gen, "diag": stage_diag}[a.stage](a)
