"""Bi-encoder (Contriever / E5 / TAS-B / BGE / GTE style) with per-model pooling, normalisation and prefixes."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# name -> (pooling, normalise, query prefix, doc prefix). Unlisted models: mean pooling, no normalisation.
REGISTRY = {
    "facebook/contriever": ("mean", False, "", ""),
    "facebook/contriever-msmarco": ("mean", False, "", ""),
    "intfloat/e5-base-unsupervised": ("mean", True, "query: ", "passage: "),
    "intfloat/e5-base-v2": ("mean", True, "query: ", "passage: "),
    "sentence-transformers/msmarco-distilbert-base-tas-b": ("cls", False, "", ""),
    "sentence-transformers/multi-qa-mpnet-base-dot-v1": ("cls", False, "", ""),
    "sentence-transformers/all-MiniLM-L6-v2": ("mean", True, "", ""),
    "BAAI/bge-base-en-v1.5": ("cls", True, "Represent this sentence for searching relevant passages: ", ""),
    "thenlper/gte-base": ("mean", True, "", ""),
    "princeton-nlp/unsup-simcse-bert-base-uncased": ("cls", True, "", ""),
}


class Encoder(torch.nn.Module):
    def __init__(self, name_or_path, q_max_len=64, d_max_len=256, device="cuda", normalize=None):
        """normalize: override the registry, e.g. True to train/evaluate a dot-product model with cosine similarity."""
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path).to(device)
        self.device, self.q_max_len, self.d_max_len = device, q_max_len, d_max_len
        default = ("mean", True, "query: ", "passage: ") if "e5" in name_or_path.lower() else ("mean", False, "", "")
        self.pooling, self.normalize, self.q_prefix, self.d_prefix = REGISTRY.get(name_or_path, default)
        if normalize is not None:
            self.normalize = normalize

    def _embed(self, texts, max_len):
        batch = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(self.device)
        out = self.model(**batch).last_hidden_state
        if self.pooling == "cls":
            emb = out[:, 0]
        else:
            mask = batch["attention_mask"].unsqueeze(-1).to(out.dtype)
            emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        if self.normalize:
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb

    def embed_queries(self, texts):
        return self._embed([self.q_prefix + t for t in texts], self.q_max_len)

    def embed_docs(self, texts):
        return self._embed([self.d_prefix + t for t in texts], self.d_max_len)

    @torch.no_grad()
    def _encode(self, fn, texts, batch_size):
        self.model.eval()
        # Sort by length for faster padding, then restore order.
        order = np.argsort([-len(t) for t in texts])
        embs = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(texts), batch_size):
                ids = order[i:i + batch_size]
                embs[ids] = fn([texts[j] for j in ids]).float().cpu().numpy()
        return embs

    def encode_queries(self, texts, batch_size=128):
        return self._encode(self.embed_queries, texts, batch_size)

    def encode_docs(self, texts, batch_size=128):
        return self._encode(self.embed_docs, texts, batch_size)

    def save(self, path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
