"""Validate the label-free twin probe against the true Cocktail source bias across many retrievers.

For each retriever (public zero-shot models + retrievers trained on synthetic queries under different LLM
shares and filters) we record:
  ref_reldelta@k    true bias: human vs Llama-2 (Cocktail) versions, on the docs that have twins
  probe_reldelta@k  label-free estimate: human vs twin (natural-prompt rewrite by another LLM family)
  proj_*            the same after projecting the label-free twin style direction out of doc embeddings

Usage: python probe.py --dataset nfcorpus [--zero_shot] [--trained]
"""
import argparse
import gc
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import dose  # noqa: E402
import mf  # noqa: E402
from synweb import data  # noqa: E402
from synweb.encoder import REGISTRY, Encoder  # noqa: E402
from synweb.evaluate import evaluate, twin_direction  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "probe")
TWIN_FAMILY = "smol"
TRAINED = [(p, m) for p in (0.0, 0.5, 1.0) for m in ("none", "rerank", "roundtrip")]


def nat_direction(enc, ds, twins, n=2000):
    ids = random.Random(0).sample(sorted(twins), min(n, len(twins)))
    return twin_direction(enc, [ds.human[d] for d in ids], [twins[d] for d in ids])


def run(enc, ds, twins, label, res_path, extra=None):
    t = time.time()
    r = evaluate(enc, ds, splits=("test",), directions={"proj": nat_direction(enc, ds, twins)}, twins=twins)
    row = {"model": label, **(extra or {}), "eval_s": round(time.time() - t), **r}
    with open(res_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("model", "ndcg@10_human_corpus", "reldelta@10", "ref_reldelta@10",
                                           "probe_reldelta@10", "proj_reldelta@10")}), flush=True)


def main(a):
    ds = data.load(a.dataset)
    twins = mf.load_rw(a.dataset, TWIN_FAMILY)
    os.makedirs(os.path.join(RUNS, a.dataset), exist_ok=True)
    res_path = os.path.join(RUNS, a.dataset, "results.jsonl")
    done = {json.loads(line)["model"] for line in open(res_path)} if os.path.exists(res_path) else set()
    print(f"[probe] {a.dataset}: {len(twins)} twins", flush=True)
    if a.zero_shot:
        for m in REGISTRY:
            if m not in done:
                enc = Encoder(m)
                run(enc, ds, twins, m, res_path, {"kind": "zero_shot"})
                del enc
                gc.collect()
                torch.cuda.empty_cache()
    if a.trained:
        args = argparse.Namespace(dataset=a.dataset)
        n = dose.pool_size(args) // 2
        for p, method in TRAINED:
            label = f"trained:p{p:g}:{method}"
            if label in done:
                continue
            rows = data.read_jsonl(dose.gen_path(a.dataset, p))
            ex = dose.select(rows, method, n, {}, ds, seed=0)
            enc = Encoder(dose.BASE)
            from synweb.train import train
            train(enc, ex, mode="none", seed=0)
            run(enc, ds, twins, label, res_path, {"kind": "trained", "p": p, "method": method})
            del enc
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nfcorpus")
    ap.add_argument("--zero_shot", action="store_true")
    ap.add_argument("--trained", action="store_true")
    main(ap.parse_args())
