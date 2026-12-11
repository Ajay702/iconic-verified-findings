"""Evidence ranker: which sentences of a document speak to a requirement?

One logistic model per requirement over hashed n-grams of the sentence, plus two
requirement-agnostic signals: the BM25 score of the sentence against the requirement
text (normalised within the document) and the sentence's relative position.

Trained on ContractNLI's train split with the gold evidence spans as positives.
Negatives are subsampled (deterministically) and re-weighted.
"""

from __future__ import annotations

import random
import zlib

from .bm25 import BM25
from .data import Document, Requirement
from .linear import BinaryLR
from .text import feature_id, hashed, ngram_strings


def sentence_features(doc: Document) -> list[dict[int, float]]:
    return [hashed(ngram_strings(s), "s:") for s in doc.sentences]


class DocFeatures:
    """Per-document cache: n-gram features per sentence and BM25 scores per requirement."""

    def __init__(self, doc: Document, reqs: list[Requirement], bm25: BM25):
        self.doc = doc
        self.ngram = sentence_features(doc)
        n = len(doc.spans)
        self.bm25: dict[str, list[float]] = {}
        sents = doc.sentences
        for r in reqs:
            raw = bm25.scores(r.text, sents)
            top = max(raw) if raw else 0.0
            self.bm25[r.rid] = [v / top if top > 0 else 0.0 for v in raw]
        self.pos = [i / max(n - 1, 1) for i in range(n)]

    def features(self, rid: str, i: int) -> dict[int, float]:
        x = dict(self.ngram[i])
        b = self.bm25[rid][i]
        x[feature_id("bm25")] = b
        x[feature_id(f"bm25bin={min(int(b * 5), 4)}")] = 1.0
        x[feature_id(f"pos={min(int(self.pos[i] * 5), 4)}")] = 1.0
        return x


class EvidenceRanker:
    def __init__(self, reqs: list[Requirement], neg_rate: float = 0.3, epochs: int = 4, seed: int = 0):
        self.reqs = reqs
        self.neg_rate, self.epochs, self.seed = neg_rate, epochs, seed
        self.models: dict[str, BinaryLR] = {}
        self.bm25 = BM25()

    def featurise(self, docs: list[Document]) -> list[DocFeatures]:
        return [DocFeatures(d, self.reqs, self.bm25) for d in docs]

    def fit(self, docs: list[Document], feats: list[DocFeatures] | None = None) -> "EvidenceRanker":
        if not self.bm25.idf:
            self.bm25.fit_idf(s for d in docs for s in d.sentences)
        feats = feats or self.featurise(docs)
        for r in self.reqs:
            # Seeded per requirement with a stable hash so results do not depend on PYTHONHASHSEED.
            rng = random.Random(self.seed * 1009 + zlib.crc32(r.rid.encode()))
            X, y, w = [], [], []
            for df in feats:
                gold = set(df.doc.evidence.get(r.rid, []))
                for i in range(len(df.doc.spans)):
                    if i in gold:
                        X.append(df.features(r.rid, i)); y.append(1); w.append(1.0)
                    elif rng.random() < self.neg_rate:
                        X.append(df.features(r.rid, i)); y.append(0); w.append(1.0 / self.neg_rate)
            # Rebalance: positives are rare, give them the weight of the negatives they compete with.
            pos = sum(y) or 1
            neg_w = sum(wi for wi, yi in zip(w, y) if yi == 0)
            pw = min(neg_w / pos / 4.0, 20.0)
            w = [pw if yi else wi for wi, yi in zip(w, y)]
            self.models[r.rid] = BinaryLR(epochs=self.epochs, seed=self.seed).fit(X, y, w)
        return self

    def score(self, df: DocFeatures, rid: str) -> list[float]:
        m = self.models[rid]
        return [m.prob(df.features(rid, i)) for i in range(len(df.doc.spans))]

    def score_all(self, feats: list[DocFeatures]) -> list[dict[str, list[float]]]:
        return [{r.rid: self.score(df, r.rid) for r in self.reqs} for df in feats]


def bm25_scores(feats: list[DocFeatures], reqs: list[Requirement]) -> list[dict[str, list[float]]]:
    """Baseline ranker: plain BM25 with the requirement text as the query."""
    return [{r.rid: list(df.bm25[r.rid]) for r in reqs} for df in feats]


def top_k(scores: list[float], k: int) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
