"""Conformal p-values and Benjamini-Hochberg / Benjamini-Yekutieli selection.

Setting (conformal selection, Jin & Candes 2023, JMLR 24:244):
  * every candidate finding j has a score s_j that depends only on the inputs
    (document, requirement, model output), never on the label;
  * the finding is "null" (a false flag) when the gold label is not the claimed issue type;
  * a labelled calibration set gives scores s_i and null indicators for findings produced
    the same way on other documents.

The p-value of a test finding is

    p_j = (1 + #{ i in calibration : null_i and s_i >= s_j }) / (n + 1)

where n counts all calibration findings in the same group. This is the "clipped score"
p-value of Jin & Candes: calibration findings that are true issues can never make a test
finding look less significant. Under exchangeability of calibration and test findings,
P(p_j <= t and finding j is false) <= t, and BH on these p-values controls the false
discovery rate (here: the false-flag rate among shown findings) at level alpha in finite
samples.

Groups (Mondrian calibration): a finding is only compared with calibration findings of the
same group, e.g. the same claimed issue type, so scores of different meaning are not mixed.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from typing import Hashable, Sequence


def conformal_pvalues(
    cal_scores: Sequence[float],
    cal_null: Sequence[bool],
    test_scores: Sequence[float],
    cal_groups: Sequence[Hashable] | None = None,
    test_groups: Sequence[Hashable] | None = None,
) -> list[float]:
    if len(cal_scores) != len(cal_null):
        raise ValueError("cal_scores and cal_null differ in length")
    cal_groups = cal_groups if cal_groups is not None else [0] * len(cal_scores)
    test_groups = test_groups if test_groups is not None else [0] * len(test_scores)
    null_sorted: dict[Hashable, list[float]] = defaultdict(list)
    n_by_group: dict[Hashable, int] = defaultdict(int)
    for s, is_null, g in zip(cal_scores, cal_null, cal_groups):
        n_by_group[g] += 1
        if is_null:
            null_sorted[g].append(s)
    for g in null_sorted:
        null_sorted[g].sort()
    out = []
    for s, g in zip(test_scores, test_groups):
        nulls = null_sorted.get(g, [])
        n = n_by_group.get(g, 0)
        at_least = len(nulls) - bisect_left(nulls, s)  # null calibration scores >= s
        out.append((1 + at_least) / (n + 1))
    return out


def harmonic(m: int) -> float:
    return sum(1.0 / k for k in range(1, m + 1))


def benjamini_hochberg(pvalues: Sequence[float], alpha: float, dependence: str = "prds") -> list[int]:
    """Indices selected by BH at level alpha. dependence='arbitrary' gives Benjamini-Yekutieli."""
    m = len(pvalues)
    if m == 0:
        return []
    level = alpha / harmonic(m) if dependence == "arbitrary" else alpha
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    k = 0
    for rank, i in enumerate(order, start=1):
        if pvalues[i] <= rank * level / m:
            k = rank
    return sorted(order[:k])


def bh_qvalues(pvalues: Sequence[float]) -> list[float]:
    """BH-adjusted p-values: finding i is selected at level alpha iff q_i <= alpha."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    q = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * m / rank)
        q[i] = running
    return q
