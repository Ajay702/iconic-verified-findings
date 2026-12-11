"""Document-level three-way verdict from the top-ranked evidence sentences.

For a (document, requirement) pair the features are:
  * n-grams of the top-k evidence sentences, weighted by their evidence score, both
    requirement-specific ("r|gram") and shared across requirements ("g|gram")
  * pooled evidence scores: max, second, mean of top-k, counts above 0.2/0.5, binned max
A single multinomial logistic model outputs P(complies), P(noncompliance), P(gap).

It is trained on out-of-fold evidence scores (cross-fitting), so at training time it sees
evidence scores as noisy as the ones it will see on new documents.
"""

from __future__ import annotations

from .data import CLASSES, Document, Requirement
from .evidence import top_k
from .linear import SoftmaxLR
from .text import feature_id, ngram_strings

K = 3


def pair_features(doc: Document, rid: str, scores: list[float], k: int = K) -> dict[int, float]:
    x: dict[int, float] = {}
    idx = top_k(scores, k)
    for i in idx:
        p = scores[i]
        for g in set(ngram_strings(doc.sentence(i))):
            for key in (f"r|{rid}|{g}", f"g|{g}"):
                f = feature_id(key)
                if p > x.get(f, 0.0):
                    x[f] = p
    top = [scores[i] for i in idx] + [0.0] * (k - len(idx))
    stats = {
        "max": top[0],
        "second": top[1] if k > 1 else 0.0,
        "mean": sum(top) / k,
        "n20": min(sum(1 for s in scores if s > 0.2), 5) / 5,
        "n50": min(sum(1 for s in scores if s > 0.5), 5) / 5,
    }
    for name, v in stats.items():
        x[feature_id(f"r|{rid}|{name}")] = v
        x[feature_id(f"g|{name}")] = v
    x[feature_id(f"r|{rid}|maxbin={min(int(top[0] * 10), 9)}")] = 1.0
    x[feature_id(f"r|{rid}|bias")] = 1.0
    return x


class VerdictModel:
    def __init__(self, reqs: list[Requirement], epochs: int = 8, seed: int = 0):
        self.reqs = reqs
        self.model = SoftmaxLR(len(CLASSES), epochs=epochs, seed=seed)

    def fit(self, docs: list[Document], ev_scores: list[dict[str, list[float]]]) -> "VerdictModel":
        X, y = [], []
        for d, sc in zip(docs, ev_scores):
            for r in self.reqs:
                X.append(pair_features(d, r.rid, sc[r.rid]))
                y.append(CLASSES.index(d.labels[r.rid]))
        self.model.fit(X, y)
        return self

    def predict(self, doc: Document, rid: str, scores: list[float]) -> dict[str, float]:
        p = self.model.probs(pair_features(doc, rid, scores))
        return dict(zip(CLASSES, p))
