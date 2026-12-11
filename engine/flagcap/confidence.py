"""Finding-confidence scorer: P(finding is correct | what the pipeline saw).

The verdict model is good at choosing a label but poor at ranking its own mistakes: its
probabilities saturate near 1.0 for right and wrong answers alike. Conformal selection only
needs a score that *ranks* findings well, so we learn one.

Features (each crossed with the claimed issue type, and with type x requirement so the
scorer learns which requirements the verdict model is unreliable on):
  * verdict log-odds of the claimed type against "complies" and against the other issue type
  * strength of the best and second-best evidence sentence (binned and linear)
  * whether the evidence check passed
Trained on out-of-fold verdicts and out-of-fold evidence scores from the train split
(nested cross-fitting), so the scorer never sees in-sample confidence.
"""

from __future__ import annotations

import math

from .linear import BinaryLR
from .text import feature_id


def _logit_diff(a: float, b: float) -> float:
    a, b = max(a, 1e-9), max(b, 1e-9)
    return max(-12.0, min(12.0, math.log(a) - math.log(b))) / 12.0


def finding_features(issue_type: str, rid: str, probs: dict[str, float], ev_sorted: list[float], check_ok: bool):
    other = "gap" if issue_type == "noncompliance" else "noncompliance"
    v = {
        "lo_c": _logit_diff(probs[issue_type], probs["complies"]),
        "lo_o": _logit_diff(probs[issue_type], probs[other]),
        "ev1": ev_sorted[0] if ev_sorted else 0.0,
        "ev2": ev_sorted[1] if len(ev_sorted) > 1 else 0.0,
    }
    x: dict[int, float] = {}
    for ns in (issue_type, f"{issue_type}|{rid}"):
        x[feature_id(f"{ns}|bias")] = 1.0
        x[feature_id(f"{ns}|check={int(check_ok)}")] = 1.0
        for k, val in v.items():
            x[feature_id(f"{ns}|{k}")] = val
            b = min(int((val + 1) * 4), 7) if k.startswith("lo") else min(int(val * 8), 7)
            x[feature_id(f"{ns}|{k}bin={b}")] = 1.0
    return x


class ConfidenceModel:
    def __init__(self, seed: int = 0):
        self.model = BinaryLR(lr=0.2, l2=1e-4, epochs=10, seed=seed)

    def fit(self, rows: list[tuple[dict[int, float], bool]]) -> "ConfidenceModel":
        self.model.fit([x for x, _ in rows], [1 if ok else 0 for _, ok in rows])
        return self

    def score(self, x: dict[int, float]) -> float:
        return self.model.prob(x)
