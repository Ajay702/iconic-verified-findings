"""Sparse logistic regression (binary and multinomial), AdaGrad, L2 on touched weights.

Small and deterministic: the only randomness is the shuffle order, seeded per call.
Feature vectors are dicts {feature_id: value}.
"""

from __future__ import annotations

import math
import random

Sparse = dict[int, float]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class BinaryLR:
    def __init__(self, lr: float = 0.3, l2: float = 1e-5, epochs: int = 5, seed: int = 0):
        self.lr, self.l2, self.epochs, self.seed = lr, l2, epochs, seed
        self.w: dict[int, float] = {}
        self.b = 0.0

    def margin(self, x: Sparse) -> float:
        w = self.w
        return self.b + sum(w.get(k, 0.0) * v for k, v in x.items())

    def prob(self, x: Sparse) -> float:
        return _sigmoid(self.margin(x))

    def fit(self, X: list[Sparse], y: list[int], weights: list[float] | None = None) -> "BinaryLR":
        rng = random.Random(self.seed)
        order = list(range(len(X)))
        g2: dict[int, float] = {}
        gb2 = 1e-8
        w = self.w
        for _ in range(self.epochs):
            rng.shuffle(order)
            for i in order:
                x = X[i]
                sw = weights[i] if weights else 1.0
                g = (self.prob(x) - y[i]) * sw
                gb2 += g * g
                self.b -= self.lr * g / math.sqrt(gb2)
                for k, v in x.items():
                    wk = w.get(k, 0.0)
                    gk = g * v + self.l2 * wk
                    acc = g2.get(k, 1e-8) + gk * gk
                    g2[k] = acc
                    w[k] = wk - self.lr * gk / math.sqrt(acc)
        return self

    def to_json(self) -> dict:
        return {"b": self.b, "w": {str(k): round(v, 6) for k, v in self.w.items() if abs(v) > 1e-6}}

    @classmethod
    def from_json(cls, d: dict) -> "BinaryLR":
        m = cls()
        m.b = d["b"]
        m.w = {int(k): v for k, v in d["w"].items()}
        return m


class SoftmaxLR:
    """Multinomial logistic regression over K classes."""

    def __init__(self, k: int, lr: float = 0.2, l2: float = 1e-5, epochs: int = 8, seed: int = 0):
        self.k, self.lr, self.l2, self.epochs, self.seed = k, lr, l2, epochs, seed
        self.w: list[dict[int, float]] = [dict() for _ in range(k)]
        self.b = [0.0] * k

    def probs(self, x: Sparse) -> list[float]:
        z = [self.b[c] + sum(self.w[c].get(f, 0.0) * v for f, v in x.items()) for c in range(self.k)]
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e)
        return [v / s for v in e]

    def fit(self, X: list[Sparse], y: list[int], weights: list[float] | None = None) -> "SoftmaxLR":
        rng = random.Random(self.seed)
        order = list(range(len(X)))
        g2 = [dict() for _ in range(self.k)]
        gb2 = [1e-8] * self.k
        for _ in range(self.epochs):
            rng.shuffle(order)
            for i in order:
                x = X[i]
                sw = weights[i] if weights else 1.0
                p = self.probs(x)
                for c in range(self.k):
                    g = (p[c] - (1.0 if y[i] == c else 0.0)) * sw
                    if g == 0.0:
                        continue
                    gb2[c] += g * g
                    self.b[c] -= self.lr * g / math.sqrt(gb2[c])
                    wc, gc = self.w[c], g2[c]
                    for f, v in x.items():
                        wf = wc.get(f, 0.0)
                        gf = g * v + self.l2 * wf
                        acc = gc.get(f, 1e-8) + gf * gf
                        gc[f] = acc
                        wc[f] = wf - self.lr * gf / math.sqrt(acc)
        return self
