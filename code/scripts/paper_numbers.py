"""Numbers for Tables 1, 4 and 5 and the filter paragraph of the paper, from runs/ (needs the per-pair score files).

Table 1: test-pair exposure split at p = .5 (Contriever, seed 0).
Table 4: exposure contrast at p = .5 (raw and placebo-corrected; the corrected one is reported) and the human-query control (LLM- vs human-version positives) on unseen pairs.
Table 5: change in PR_H from round-trip filtering vs no filter at p = .5, paired by seed, three seeds (c1.py runs),
          on test pairs unseen by both models.
          An earlier one-seed pilot of the Contriever rows is in runs/c3 (pilot_c3.py --p2).
Sec 3.1: near-copies of training documents among unseen test documents.
Filter paragraph: monoT5 mean score by LLM share and the LLM share it keeps (FiQA), from the generation pools.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from synweb.pairwise import corrected_exposure, paired_diff  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs")
CONDS = ["fiqa_llama", "nfcorpus_llama", "scifact_llama", "nfcorpus_smol", "scifact_smol"]


def results(path):
    return {json.loads(line)["label"]: json.loads(line) for line in open(path)} if os.path.exists(path) else {}


def pairs(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else None


def excl0(ci):
    return ci[1] > 0 or ci[2] < 0


if __name__ == "__main__":
    print("== Table 1: exposure split at p=.5 (Contriever, seed 0)")
    for c in CONDS[:3]:
        r = results(f"{RUNS}/c1/{c}/results.jsonl")["contriever_none_p0.5_s0"]
        print(f"  {c}: test pairs {r['n_pairs']}, unseen {r['n_unseen']}, seen as human {r.get('n_seen_human', 0)}, "
              f"seen as LLM {r.get('n_seen_llm', 0)}, train pairs {r['n_train']}")

    print("\n== Table 4a (raw, not reported): exposure contrast at p=.5, mean±sd over seeds, seeds with CI excluding 0")
    for c in CONDS:
        res = results(f"{RUNS}/c1/{c}/results.jsonl")
        for b in ("contriever", "e5unsup"):
            cs = [res[f"{b}_none_p0.5_s{s}"]["exposure_contrast"] for s in (0, 1, 2) if f"{b}_none_p0.5_s{s}" in res]
            v = [x[0] for x in cs]
            print(f"  {c:15s} {b:10s} {np.mean(v):+.3f}±{np.std(v, ddof=1):.3f}  {sum(map(excl0, cs))}/{len(cs)}")

    print("\n== Table 4a (reported): placebo-corrected exposure, C(p=.5) - mean of C(p=0), C(p=1) on the p=.5 split")
    print("   mean±sd over seeds, seeds with CI excluding 0, CI width range, per-seed values")
    for c in CONDS:
        for b in ("contriever", "e5unsup"):
            out = []
            for s in (0, 1, 2):
                h, z, o = (pairs(f"{RUNS}/c1/{c}/pairs/{b}_none_p{p}_s{s}.jsonl") for p in ("0.5", "0", "1"))
                if h and z and o:
                    out.append(corrected_exposure(h, z, o))
            v = [x[0] for x in out]
            print(f"  {c:15s} {b:10s} {np.mean(v):+.3f}±{np.std(v, ddof=1):.3f}  {sum(map(excl0, out))}/{len(out)}  "
                  f"width {min(x[2] - x[1] for x in out):.3f}-{max(x[2] - x[1] for x in out):.3f}  "
                  + " ".join(f"{x:+.3f}" for x in v))

    print("\n== Table 4b: human queries, LLM- minus human-version positives, unseen pairs")
    for c in ("fiqa_llama", "scifact_llama"):
        for b in ("contriever", "e5unsup"):
            out = []
            for s in (0, 1, 2):
                a = pairs(f"{RUNS}/c1/{c}/pairs/{b}_xion_llm_s{s}.jsonl")
                h = pairs(f"{RUNS}/c1/{c}/pairs/{b}_xion_human_s{s}.jsonl")
                if a and h:
                    d, lo, hi, n = paired_diff(a, h, "unseen")
                    out.append((d, lo, hi))
            v = [x[0] for x in out]
            print(f"  {c:15s} {b:10s} {np.mean(v):+.3f}±{np.std(v, ddof=1):.3f}  "
                  f"{sum(1 for x in out if x[1] > 0 or x[2] < 0)}/{len(out)}")

    print("\n== Table 5: round-trip filter minus no filter at p=.5, same seed (c1.py runs)")
    print("   on test pairs unseen by both models (a filter picks its own training documents from the whole pool)")
    print("   mean±sd over seeds, seeds with CI below / above 0, per-seed values")
    for b in ("contriever", "e5unsup"):
        for ds in ("nfcorpus", "fiqa"):
            for f in ("bm25", "contriever", "e5unsup"):
                out = []
                for s in (0, 1, 2):
                    a = pairs(f"{RUNS}/c1/{ds}_llama/pairs/{b}_rt_{f}_p0.5_s{s}.jsonl")
                    base_ = pairs(f"{RUNS}/c1/{ds}_llama/pairs/{b}_none_p0.5_s{s}.jsonl")
                    if a and base_:
                        unseen_base = {(r["qid"], r["doc_id"]) for r in base_ if r["exposure"] == "unseen"}
                        a = [r for r in a if r["exposure"] == "unseen" and (r["qid"], r["doc_id"]) in unseen_base]
                        out.append(paired_diff(a, base_)[:3])
                if not out:
                    continue
                v = [x[0] for x in out]
                sd = np.std(v, ddof=1) if len(v) > 1 else float("nan")
                print(f"  trained {b:10s} {ds:9s} {f:10s} filter {np.mean(v):+.3f}±{sd:.3f}  "
                      f"{sum(x[2] < 0 for x in out)}-/{sum(x[1] > 0 for x in out)}+ of {len(out)}  "
                      + " ".join(f"{x[0]:+.3f}" for x in out))

    print("\n== Sec 3.1: unseen test docs that are near-copies of training docs (>= 50% shared 8-word sequences)")
    if os.path.exists(f"{RUNS}/dose/nfcorpus/gen_p050.jsonl"):
        import re
        import dose
        from synweb import data
        norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()  # noqa: E731

        def shingles(t, k=8):
            w = norm(t).split()
            return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}

        for name in ("fiqa", "nfcorpus", "scifact"):
            ds = data.load(name)
            rows = [r for r in data.read_jsonl(f"{RUNS}/dose/{name}/gen_p050.jsonl") if r["doc_id"] in ds.human]
            train = dose.fixed_subset(rows, len(rows) // 2)
            seen = set().union(*(shingles(ds.human[d]) for d in train))
            test = {d for dd in ds.qrels["test"].values() for d in dd if d in ds.human}
            unseen = [d for d in test if d not in train]
            near = [d for d in unseen if len(shingles(ds.human[d]) & seen) / len(shingles(ds.human[d])) >= 0.5]
            print(f"  {name}: {len(near)} of {len(unseen)} unseen test docs")
    else:
        print("  skipped: generation pools missing, run code/scripts/rebuild_pools.py after download_data.py")

    print("\n== Filter paragraph: monoT5 on FiQA (generation pools)")
    if not os.path.exists(f"{RUNS}/dose/fiqa/gen_p050.jsonl"):
        print("  skipped: generation pools missing, run code/scripts/rebuild_pools.py after download_data.py")
        sys.exit(0)
    for p in ("p000", "p050", "p100"):
        rows = [json.loads(line) for line in open(f"{RUNS}/dose/fiqa/gen_{p}.jsonl")]
        sel = sorted(rows, key=lambda r: -r["rerank"])[: len(rows) // 2]
        print(f"  {p}: mean monoT5 score {np.mean([r['rerank'] for r in rows]):.3f}, pool LLM share "
              f"{np.mean([not r['pos_is_human'] for r in rows]):.3f}, kept LLM share {np.mean([not r['pos_is_human'] for r in sel]):.3f}")
