"""Standard verification filters for synthetic (query, positive) pairs.

rerank_scores: InPars-v2-style monoT5 relevance probability P("true" | query, doc).
roundtrip_keep: Promptagator-style consistency - keep a pair if its source doc is in the retriever's top-k.
"""
import numpy as np
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from .evaluate import search


@torch.no_grad()
def rerank_scores(pairs, model="castorini/monot5-base-msmarco-10k", batch_size=64, max_len=512, device="cuda"):
    """pairs: list of (query, doc). Returns P(true) per pair."""
    tok = AutoTokenizer.from_pretrained(model)
    m = T5ForConditionalGeneration.from_pretrained(model, torch_dtype=torch.bfloat16).to(device).eval()
    true_id, false_id = tok.encode("true")[0], tok.encode("false")[0]
    start = torch.full((1, 1), m.config.decoder_start_token_id, device=device)
    scores = []
    for i in range(0, len(pairs), batch_size):
        texts = [f"Query: {q} Document: {d} Relevant:" for q, d in pairs[i:i + batch_size]]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        logits = m(**enc, decoder_input_ids=start.expand(len(texts), 1)).logits[:, 0, [true_id, false_id]]
        scores.extend(torch.softmax(logits.float(), -1)[:, 0].cpu().tolist())
    del m
    torch.cuda.empty_cache()
    return np.array(scores)


def roundtrip_keep(encoder, rows, corpus, k=20, batch_size=128):
    """corpus: {doc_key: text}; rows need 'query' and 'doc_key'. Returns bool mask."""
    keys = list(corpus)
    pos = {key: i for i, key in enumerate(keys)}
    d_emb = encoder.encode_docs([corpus[key] for key in keys], batch_size=batch_size)
    q_emb = encoder.encode_queries([r["query"] for r in rows], batch_size=batch_size)
    _, idx = search(q_emb, d_emb, k)
    return np.array([pos[r["doc_key"]] in set(idx[i]) for i, r in enumerate(rows)])
