"""Dense retrieval evaluation: effectiveness (nDCG) and source bias (Cocktail protocol).

Source bias: retrieve over a mixed corpus (human version + other version of every doc). NDCG is computed twice,
once treating only the human versions of relevant docs as relevant (H) and once only the other versions (L).
Relative Δ = (H - L) / ((H + L) / 2) * 100; negative means the retriever prefers the other (LLM) version.

Twin probe: the same protocol with the Llama-2 versions replaced by twins, i.e. rewrites made by any open LLM.
It needs no paired human/LLM corpus, only the human corpus and its existing relevance judgments.
"""
import math

import faiss
import numpy as np

from .data import H, L


def ndcg_at_k(ranked, rels, k):
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def search(q_emb, d_emb, k=100):
    index = faiss.IndexFlatIP(d_emb.shape[1])
    index.add(d_emb.astype(np.float32))
    scores, idx = index.search(q_emb.astype(np.float32), k)
    return scores, idx


def rel_delta(h, l):
    return 0.0 if h + l == 0 else (h - l) / ((h + l) / 2) * 100


def twin_direction(encoder, docs, twins, batch_size=128):
    """Label-free style direction: mean of e(twin) - e(doc) over (doc, LLM rewrite) pairs, unit-normalised."""
    diff = encoder.encode_docs(twins, batch_size=batch_size) - encoder.encode_docs(docs, batch_size=batch_size)
    u = diff.mean(0)
    return u / np.linalg.norm(u)


def project_out(emb, u):
    """Remove a unit direction u (d,) or the span of orthonormal rows U (k, d)."""
    if u.ndim == 2:
        return emb - (emb @ u.T) @ u
    return emb - np.outer(emb @ u, u)


def style_subspace(directions):
    """Orthonormal basis (k, d) for the span of several (e.g. per-generator-family) style directions."""
    q, _ = np.linalg.qr(np.stack(directions).T)
    return q.T


def source_bias(q_emb, qids, qrels, ids, emb_h, emb_o, ks):
    """Cocktail-style bias of a retriever over the corpus {human versions} ∪ {other versions} of `ids`."""
    idset = set(ids)
    m_ids = [H + d for d in ids] + [L + d for d in ids]
    _, idx = search(q_emb, np.concatenate([emb_h, emb_o]), 100)
    per_k = {k: ([], []) for k in ks}
    human_share = []
    for i, q in enumerate(qids):
        rel = {d: r for d, r in qrels[q].items() if d in idset}
        if not rel:
            continue
        ranked = [m_ids[j] for j in idx[i]]
        for k in ks:
            per_k[k][0].append(ndcg_at_k(ranked, {H + d: r for d, r in rel.items()}, k))
            per_k[k][1].append(ndcg_at_k(ranked, {L + d: r for d, r in rel.items()}, k))
        human_share.append(np.mean([d.startswith(H) for d in ranked[:10]]))
    out = {}
    for k in ks:
        nh, nl = float(np.mean(per_k[k][0])), float(np.mean(per_k[k][1]))
        out[f"ndcg@{k}_H"], out[f"ndcg@{k}_L"] = nh, nl
        out[f"reldelta@{k}"] = rel_delta(nh, nl)
    out["human_share@10"] = float(np.mean(human_share))
    return out


def evaluate(encoder, ds, splits=("test",), ks=(1, 3, 5, 10), batch_size=128, directions=None, twins=None):
    """Metrics for the first split are unprefixed; other splits (e.g. dev, used for model selection) get a
    '<split>_' prefix. Document embeddings are computed once and shared across splits.

    directions: optional {name: unit vector or orthonormal rows}; each adds metrics (prefixed '<name>_') with
        that direction/subspace projected out of every document embedding (no source labels needed).
    twins: optional {doc_id: rewrite of the human doc}. Adds 'probe_*' (bias of human vs twin) and 'ref_*'
        (Cocktail bias of human vs Llama-2 restricted to the same docs, for like-for-like comparison).
    """
    h_ids = list(ds.human)
    pos = {d: i for i, d in enumerate(h_ids)}
    h_emb = encoder.encode_docs([ds.human[d] for d in h_ids], batch_size=batch_size)
    l_emb = encoder.encode_docs([ds.llm[d] for d in h_ids], batch_size=batch_size)
    t_ids = [d for d in h_ids if twins and twins.get(d, "").strip()]
    t_emb = encoder.encode_docs([twins[d] for d in t_ids], batch_size=batch_size) if t_ids else None
    sub = np.array([pos[d] for d in t_ids], dtype=int)

    variants = {"": (h_emb, l_emb, t_emb)}
    for name, u in (directions or {}).items():
        variants[name + "_"] = (project_out(h_emb, u), project_out(l_emb, u),
                                project_out(t_emb, u) if t_emb is not None else None)
    out = {}
    for n, split in enumerate(s for s in splits if s in ds.qrels):
        qrels = ds.qrels[split]
        qids = [q for q in qrels if q in ds.queries]
        q_emb = encoder.encode_queries([ds.queries[q] for q in qids], batch_size=batch_size)
        sp = "" if n == 0 else f"{split}_"
        for prefix, (he, le, te) in variants.items():
            res = {}
            _, idx = search(q_emb, he, 100)
            res["ndcg@10_human_corpus"] = float(np.mean(
                [ndcg_at_k([h_ids[j] for j in idx[i]], qrels[q], 10) for i, q in enumerate(qids)]))
            res.update(source_bias(q_emb, qids, qrels, h_ids, he, le, ks))
            res["n_queries"] = len(qids)
            if te is not None:
                res.update({f"ref_{k}": v for k, v in source_bias(q_emb, qids, qrels, t_ids, he[sub], le[sub], ks).items()})
                res.update({f"probe_{k}": v for k, v in source_bias(q_emb, qids, qrels, t_ids, he[sub], te, ks).items()})
            out.update({f"{prefix}{sp}{k}": v for k, v in res.items()})
    return out
