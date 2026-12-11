"""BM25 over the sentences of one document: the requirement text is the query.

Used two ways: as the baseline evidence ranker, and as a requirement-agnostic feature
inside the learned ranker. IDF comes from a background corpus of sentences so that
single short documents still get sensible weights.
"""

from __future__ import annotations

import math
from collections import Counter

from .text import tokens


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.idf: dict[str, float] = {}
        self.default_idf = 0.0

    def fit_idf(self, sentences) -> "BM25":
        df: Counter = Counter()
        n = 0
        for s in sentences:
            n += 1
            df.update(set(tokens(s)))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.default_idf = math.log(1 + (n + 0.5) / 0.5)
        return self

    def scores(self, query: str, sentences: list[str]) -> list[float]:
        q = [t for t in set(tokens(query))]
        docs = [tokens(s) for s in sentences]
        avg = (sum(len(d) for d in docs) / len(docs)) if docs else 1.0
        out = []
        for d in docs:
            tf = Counter(d)
            norm = self.k1 * (1 - self.b + self.b * len(d) / max(avg, 1e-9))
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, self.default_idf) * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out
