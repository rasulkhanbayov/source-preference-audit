"""Contrastive fine-tuning of a bi-encoder on (query, positive[, twin]) pairs.

Loss modes for the twin (an LLM rewrite of the positive with the same meaning):
  none      - InfoNCE with in-batch negatives only (twins unused).
  twin_inv  - both positive and twin count as positives; plus symmetric penalty lambda * |s(q,d) - s(q,d')|.
              (First TWIN version. Because twins are always LLM-written, this adds LLM-style positives and
              shifts bias toward LLM text.)
  twin_pen  - InfoNCE on the original positive only (twin excluded from negatives) plus the symmetric
              penalty lambda * |s(q,d) - s(q,d')|.
  twin_emb  - InfoNCE on the original positive only plus lambda * (1 - cos(e(d), e(d'))): query-independent
              document-embedding invariance.
  hinge     - Dai et al. KDD'24: InfoNCE + lambda * max(0, s(q, d_llm) - s(q, d_human)); needs source labels.
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(encoder, examples, mode="none", lam=0.1, epochs=3, min_steps=300, batch_size=64, lr=2e-5,
          temperature=0.05, warmup=0.1, seed=0, log_every=50):
    """examples: list of dicts with keys query, pos, and (for twin modes) twin; hinge also needs pos_is_human."""
    set_seed(seed)
    model = encoder.model
    if mode != "none":
        # Twin modes encode 2x documents per batch; checkpointing keeps long-document datasets within 16 GB.
        model.gradient_checkpointing_enable()
    model.train()
    steps_per_epoch = math.ceil(len(examples) / batch_size)
    total = max(min_steps, epochs * steps_per_epoch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(warmup * total))) * max(0.0, (total - s) / total))
    step, history = 0, []
    while step < total:
        order = list(range(len(examples)))
        random.shuffle(order)
        for i in range(0, len(order) - batch_size + 1 if len(order) >= batch_size else 1, batch_size):
            batch = [examples[j] for j in order[i:i + batch_size]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = encoder.embed_queries([b["query"] for b in batch]).float()
                d = encoder.embed_docs([b["pos"] for b in batch]).float()
                n = len(batch)
                labels = torch.arange(n, device=q.device)
                if mode == "none":
                    loss = F.cross_entropy(q @ d.T / temperature, labels)
                    aux = torch.zeros((), device=q.device)
                else:
                    t = encoder.embed_docs([b["twin"] for b in batch]).float()
                    s_all = torch.cat([q @ d.T, q @ t.T], dim=1) / temperature  # [n, 2n]
                    s_pos, s_twin = (q * d).sum(-1), (q * t).sum(-1)
                    if mode == "twin_inv":
                        # Multi-positive InfoNCE: own doc and own twin are both positives, never negatives.
                        pos_mask = torch.zeros_like(s_all, dtype=torch.bool)
                        pos_mask[labels, labels] = True
                        pos_mask[labels, labels + n] = True
                        loss = (torch.logsumexp(s_all, 1) - torch.logsumexp(s_all.masked_fill(~pos_mask, -1e4), 1)).mean()
                        aux = (s_pos - s_twin).abs().mean()
                    elif mode == "twin_pen":
                        s_all[labels, labels + n] = -1e4
                        loss = F.cross_entropy(s_all, labels)
                        aux = (s_pos - s_twin).abs().mean()
                    elif mode == "twin_emb":
                        # Query-independent: pull e(d) and e(d') together so the style direction is not encoded.
                        s_all[labels, labels + n] = -1e4
                        loss = F.cross_entropy(s_all, labels)
                        aux = (1 - F.cosine_similarity(d, t, dim=-1)).mean()
                    elif mode == "hinge":
                        # Twin must not be a negative for its own query.
                        s_all[labels, labels + n] = -1e4
                        loss = F.cross_entropy(s_all, labels)
                        is_h = torch.tensor([b["pos_is_human"] for b in batch], device=q.device)
                        s_h = torch.where(is_h, s_pos, s_twin)
                        s_l = torch.where(is_h, s_twin, s_pos)
                        aux = F.relu(s_l - s_h).mean()
                    else:
                        raise ValueError(mode)
                    loss = loss + lam * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % log_every == 0:
                history.append({"step": step, "loss": float(loss), "aux": float(aux)})
            if step >= total:
                break
    if mode != "none":
        model.gradient_checkpointing_disable()
    model.eval()
    return history
