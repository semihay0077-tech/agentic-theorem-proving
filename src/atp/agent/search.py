"""Vectorised search over the Stage 2 BM25 index. Same formula, same order of operations and same tie-breaking as
`BM25Index.search` (checked by a test), but fast enough for many concurrent episodes."""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..retrieval.bm25 import BM25Index


class FastBM25:
    def __init__(self, index: BM25Index):
        self.doc_ids, self.n_docs = index.doc_ids, index.n_docs
        dl = np.asarray(index.doc_len, dtype=np.float64)
        base = index.k1 * (1 - index.b + index.b * dl / (index.avgdl or 1.0))
        self.k1, self.terms = index.k1, {}
        for t, plist in index.postings.items():
            a = np.asarray(plist, dtype=np.int64).reshape(-1, 2)
            tf = a[:, 1].astype(np.float64)
            self.terms[t] = (a[:, 0].astype(np.int32), tf, tf + base[a[:, 0]], index.idf(t))

    def search(self, query_tokens: list[str], k: int = 5, exclude: set[str] | None = None) -> list[tuple[str, float]]:
        exclude = exclude or set()
        acc = np.zeros(self.n_docs)
        for t, qtf in Counter(query_tokens).items():
            if t in self.terms:
                idx, tf, denom, w = self.terms[t]
                acc[idx] += qtf * w * tf * (self.k1 + 1) / denom
        n = min(k + len(exclude), self.n_docs)
        if n == 0:
            return []
        cut = np.partition(acc, self.n_docs - n)[self.n_docs - n]
        cand = np.nonzero((acc >= cut) & (acc > 0))[0]
        cand = cand[np.lexsort((cand, -acc[cand]))][:n]
        out = [(self.doc_ids[i], round(float(acc[i]), 6)) for i in cand if self.doc_ids[i] not in exclude]
        return out[:k]
