"""Evidence check: does the cited text actually support the finding?

  * A non-compliance finding must cite at least one sentence that clearly addresses the
    requirement: best sentence's evidence log-odds >= tau_found[r]. If nothing in the document speaks to
    the requirement, the document cannot contradict it.
  * A gap finding claims the document is silent. It fails if some sentence clearly addresses
    the requirement: best sentence's evidence log-odds >= tau_silent[r].

Thresholds are set on out-of-fold training scores (in log-odds) so that ~95% of true
non-compliance findings and ~90% of true gap findings pass.
Failing findings are not deleted: their score drops by 1, which sends them to the
low-confidence tray. Because the check is a fixed function of the inputs, applying it
before calibration keeps the conformal guarantee intact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .data import Document, Requirement


def logit_max(scores: list[float]) -> float:
    """Strength of the best sentence in log-odds: probabilities saturate near 1.0, log-odds do not."""
    m = min(max(max(scores) if scores else 0.0, 1e-12), 1 - 1e-12)
    return math.log(m / (1 - m))


def _quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


@dataclass
class EvidenceCheck:
    tau_found: dict[str, float]
    tau_silent: dict[str, float]

    @classmethod
    def fit(
        cls,
        docs: list[Document],
        ev_scores: list[dict[str, list[float]]],
        reqs: list[Requirement],
        pass_rate_found: float = 0.95,
        pass_rate_silent: float = 0.90,
        min_per_req: int = 20,
    ) -> "EvidenceCheck":
        found_all, silent_all = [], []
        found: dict[str, list[float]] = {r.rid: [] for r in reqs}
        silent: dict[str, list[float]] = {r.rid: [] for r in reqs}
        for d, sc in zip(docs, ev_scores):
            for r in reqs:
                m = logit_max(sc[r.rid])
                lab = d.labels[r.rid]
                if lab == "noncompliance":
                    found[r.rid].append(m); found_all.append(m)
                elif lab == "gap":
                    silent[r.rid].append(m); silent_all.append(m)
        tf, ts = {}, {}
        for r in reqs:
            f = found[r.rid] if len(found[r.rid]) >= min_per_req else found_all
            s = silent[r.rid] if len(silent[r.rid]) >= min_per_req else silent_all
            tf[r.rid] = _quantile(f, 1 - pass_rate_found)
            ts[r.rid] = _quantile(s, pass_rate_silent)
        return cls(tf, ts)

    def passes(self, issue_type: str, rid: str, scores: list[float]) -> bool:
        m = logit_max(scores)
        if issue_type == "noncompliance":
            return m >= self.tau_found[rid]
        if issue_type == "gap":
            return m < self.tau_silent[rid]
        raise ValueError(issue_type)

    def to_json(self) -> dict:
        return {"tau_found": self.tau_found, "tau_silent": self.tau_silent}
