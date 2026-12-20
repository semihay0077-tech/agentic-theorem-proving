"""Self-contained Okapi BM25 (no third-party dependency), deterministic and serialisable.

score(q, d) = sum_t idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))           (non-negative "BM25+"-style idf)
Ties are broken by document index, so rankings are fully deterministic.
"""
from __future__ import annotations

import gzip
import heapq
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..config import canonical_json

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9']*|\d+|[^\sA-Za-z0-9_.,()\[\]{}:]")


def tokenize(text: str) -> list[str]:
    """Split identifiers on '.', '_' and camelCase; keep numbers and mathematical symbols as tokens."""
    toks: list[str] = []
    for raw in re.split(r"[\s.,_()\[\]{}:]+", text or ""):
        if not raw:
            continue
        for part in _TOKEN.findall(raw):
            if part[0].isalpha():
                toks.extend(p.lower() for p in _CAMEL.split(part) if p)
            else:
                toks.append(part)
    return toks


def document_tokens(rec: dict, name_weight: int = 2, include_doc: bool = True) -> list[str]:
    toks = tokenize(rec["name"]) * max(1, name_weight) + tokenize(rec.get("type", ""))
    if include_doc and rec.get("doc"):
        toks += tokenize(rec["doc"])
    return toks


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.avgdl = 0.0

    @classmethod
    def build(cls, docs, k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        """docs: any iterable of (doc_id, tokens); a generator avoids holding all token lists in memory."""
        idx = cls(k1, b)
        post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, (doc_id, toks) in enumerate(docs):
            idx.doc_ids.append(doc_id)
            idx.doc_len.append(len(toks))
            for t, tf in sorted(Counter(toks).items()):
                post[t].append((i, tf))
        idx.postings = dict(sorted(post.items()))
        idx.avgdl = (sum(idx.doc_len) / len(idx.doc_len)) if idx.doc_len else 0.0
        return idx

    @property
    def n_docs(self) -> int:
        return len(self.doc_ids)

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query_tokens: list[str]) -> dict[int, float]:
        acc: dict[int, float] = defaultdict(float)
        for t, qtf in Counter(query_tokens).items():
            plist = self.postings.get(t)
            if not plist:
                continue
            w = self.idf(t)
            for i, tf in plist:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0))
                acc[i] += qtf * w * tf * (self.k1 + 1) / denom
        return acc

    def search(self, query_tokens: list[str], k: int = 5, exclude: set[str] | None = None) -> list[tuple[str, float]]:
        acc = self.scores(query_tokens)
        exclude = exclude or set()
        best = heapq.nsmallest(k + len(exclude), acc.items(), key=lambda kv: (-kv[1], kv[0]))
        out = [(self.doc_ids[i], round(s, 6)) for i, s in best if self.doc_ids[i] not in exclude]
        return out[:k]

    # -------------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {"format": "atp-bm25-v1", "k1": self.k1, "b": self.b, "doc_ids": self.doc_ids,
                "doc_len": self.doc_len, "postings": self.postings, "avgdl": self.avgdl}

    def fingerprint(self) -> str:
        """Streaming SHA-256 over the index content (no large intermediate string)."""
        import hashlib
        h = hashlib.sha256()
        h.update(canonical_json({"format": "atp-bm25-v1", "k1": self.k1, "b": self.b,
                                 "avgdl": round(self.avgdl, 9)}).encode())
        for doc_id, n in zip(self.doc_ids, self.doc_len):
            h.update(doc_id.encode("utf-8")); h.update(b"\x00"); h.update(str(n).encode()); h.update(b"\x01")
        for term in sorted(self.postings):
            h.update(term.encode("utf-8")); h.update(b"\x02")
            for i, tf in self.postings[term]:
                h.update(f"{i},{tf};".encode())
        return h.hexdigest()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, separators=(",", ":"))
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("format") != "atp-bm25-v1":
            raise ValueError(f"Unknown index format in {path}")
        idx = cls(d["k1"], d["b"])
        idx.doc_ids, idx.doc_len, idx.avgdl = d["doc_ids"], d["doc_len"], d["avgdl"]
        idx.postings = {t: [tuple(x) for x in pl] for t, pl in d["postings"].items()}
        return idx
