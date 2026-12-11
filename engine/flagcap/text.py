"""Tokenisation and hashed sparse features.

Contract language turns on small words ("shall not", "except", "only", "may"), so we keep
stop words, add bigrams, and mark tokens that sit inside a negation scope.
"""

from __future__ import annotations

import re
import zlib

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
NEGATORS = frozenset({"not", "no", "never", "neither", "nor", "without", "none", "cannot", "n't"})
SCOPE_END = frozenset({",", ";", ":", "."})
DIM = 1 << 20


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("’", "'"))


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & (DIM - 1)


def ngram_strings(text: str) -> list[str]:
    """Unigrams, bigrams and negation-scoped unigrams (NEG_x for up to 4 tokens after a negator)."""
    toks = tokens(text)
    out = list(toks)
    out.extend(f"{a}_{b}" for a, b in zip(toks, toks[1:]))
    neg = 0
    for t in toks:
        if t in NEGATORS or t.endswith("n't"):
            neg = 4
            continue
        if neg:
            out.append("NEG_" + t)
            neg -= 1
    return out


def hashed(strings, prefix: str = "") -> dict[int, float]:
    """Binary bag of hashed features with an optional namespace prefix."""
    feats: dict[int, float] = {}
    for s in strings:
        feats[_h(prefix + s)] = 1.0
    return feats


def l2_normalise(feats: dict[int, float]) -> dict[int, float]:
    n = sum(v * v for v in feats.values()) ** 0.5
    if n == 0:
        return feats
    return {k: v / n for k, v in feats.items()}


def feature_id(name: str) -> int:
    return _h(name)
