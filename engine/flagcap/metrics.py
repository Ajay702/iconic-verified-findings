"""Small statistics helpers: Wilson interval, document bootstrap, ranking metrics."""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def bootstrap_ci(
    groups: Sequence, stat: Callable[[Sequence], float], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap over groups (documents), 95% interval."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [groups[rng.randrange(len(groups))] for _ in groups]
        vals.append(stat(sample))
    return (percentile(vals, 0.025), percentile(vals, 0.975))


def average_precision(ranking: Sequence[int], relevant: set[int]) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, i in enumerate(ranking, start=1):
        if i in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def precision_recall_at_k(ranking: Sequence[int], relevant: set[int], k: int) -> tuple[float, float]:
    top = ranking[:k]
    hit = sum(1 for i in top if i in relevant)
    return (hit / k if k else 0.0, hit / len(relevant) if relevant else 0.0)
