"""Minimal BM25 (k1=0.9, b=0.4, Pyserini defaults) over an in-memory corpus, using sparse matrices.

Collection statistics (idf, average length) come from the corpus given at construction; any document text can then be
scored against them, so human and LLM versions of a document are scored on equal terms.
"""
import re
from collections import Counter

import numpy as np
from scipy import sparse

TOKEN = re.compile(r"\w+")


def tokenize(text):
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, corpus, k1=0.9, b=0.4):
        self.k1, self.b, self.vocab = k1, b, {}
        tf, lengths = self._tf(corpus, grow=True)
        self.avg_len = float(lengths.mean())
        df = np.bincount(tf.tocoo().col, minlength=len(self.vocab))
        self.idf = np.log(1 + (len(corpus) - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.weights = self._weigh(tf, lengths)  # corpus docs × vocab

    def _tf(self, docs, grow=False):
        rows, cols, vals, lengths = [], [], [], []
        for i, d in enumerate(docs):
            counts = Counter(tokenize(d))
            lengths.append(sum(counts.values()))
            for t, c in counts.items():
                j = self.vocab.setdefault(t, len(self.vocab)) if grow else self.vocab.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
                    vals.append(c)
        tf = sparse.coo_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype=np.float32)
        return tf, np.array(lengths, dtype=np.float32)

    def _weigh(self, tf, lengths):
        tf = tf.tocoo()
        norm = self.k1 * (1 - self.b + self.b * lengths / max(self.avg_len, 1e-9))
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        return sparse.csr_matrix((w, (tf.row, tf.col)), shape=(tf.shape[0], len(self.vocab)))

    def _queries(self, queries):
        rows, cols, vals = [], [], []
        for i, q in enumerate(queries):
            for t in set(tokenize(q)):
                j = self.vocab.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
                    vals.append(self.idf[j])
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(queries), len(self.vocab)), dtype=np.float32)

    def score_corpus(self, queries):
        """Dense (n_queries × n_corpus_docs) score matrix."""
        return (self._queries(queries) @ self.weights.T).toarray()

    def score_pairs(self, queries, docs):
        """Scores of aligned (query, doc) pairs; docs need not be in the corpus."""
        tf, lengths = self._tf(docs)
        d = self._weigh(tf, lengths)
        return np.asarray(self._queries(queries).multiply(d).sum(1)).ravel()
