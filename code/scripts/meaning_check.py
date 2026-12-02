"""Automatic meaning-preservation check for the SmolLM2 rewrites (no human annotation), mirroring Cocktail's
embedding-similarity check for its Llama-2 rewrites.

For every document of NFCorpus and SciFact, cosine similarity under an independent embedding model (BGE-base, not one
of the retrievers we train) between the human version and (a) its SmolLM2 rewrite, (b) its Llama-2 rewrite, and
(c) a random other human document. Writes runs/mf/meaning_check.json.
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import mf  # noqa: E402
from synweb import data  # noqa: E402
from synweb.encoder import Encoder  # noqa: E402

MODEL = "BAAI/bge-base-en-v1.5"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "mf", "meaning_check.json")

if __name__ == "__main__":
    enc = Encoder(MODEL, d_max_len=512)
    result = {"model": MODEL}
    for name in ("nfcorpus", "scifact"):
        ds = data.load(name)
        rw = mf.load_rw(name, "smol")
        ids = [d for d in ds.human if rw.get(d, "").strip()]
        h = enc.encode_docs([ds.human[d] for d in ids])
        s = enc.encode_docs([rw[d] for d in ids])
        lm = enc.encode_docs([ds.llm[d] for d in ids])
        perm = list(range(len(ids)))
        random.Random(0).shuffle(perm)
        perm = [p if p != i else (p + 1) % len(ids) for i, p in enumerate(perm)]  # never pair a document with itself
        cos = lambda a, b: np.sum(a * b, 1)  # noqa: E731  (BGE embeddings are unit-normalised)
        c_s, c_l, c_r = cos(h, s), cos(h, lm), cos(h, h[perm])
        thr = float(np.percentile(c_r, 99))
        result[name] = {
            "n_docs": len(ids),
            "mean": {"smol": float(c_s.mean()), "llama": float(c_l.mean()), "random": float(c_r.mean())},
            "median": {"smol": float(np.median(c_s)), "llama": float(np.median(c_l)), "random": float(np.median(c_r))},
            "p05": {"smol": float(np.percentile(c_s, 5)), "llama": float(np.percentile(c_l, 5))},
            "random_p99": thr,
            "share_above_random_p99": {"smol": float((c_s > thr).mean()), "llama": float((c_l > thr).mean())},
        }
        print(name, json.dumps(result[name]), flush=True)
    json.dump(result, open(OUT, "w"), indent=1)
