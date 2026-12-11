"""Repeated-split evaluation of the false-flag guarantee.

The 184 dev + test contracts are split at random, by document, into a calibration half and a
test half, 200 times. For each split and each alpha we run conformal selection on the test
half and measure the real false-flag rate (FDP) among shown findings, using the gold labels.

Reported per method and alpha: mean FDP (the quantity BH bounds), 90th / 95th percentile,
share of splits at or under alpha, findings shown, true issues kept, and the same split by
issue type. Baselines (no calibration) are evaluated on the same test halves.
"""

from __future__ import annotations

import json
import random

from .data import CLASSES
from .findings import Candidate, baseline, candidate, select, summarise
from .metrics import bootstrap_ci, percentile, wilson

ALPHAS = [0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30]
HEADLINE_ALPHAS = [0.05, 0.10, 0.20]
MAIN = "bh_per_type"
MAIN_METHOD = "bh_per_type"
METHODS = {
    "bh_per_type": ("bh_per_type", "type"),
    "bh_type": ("bh", "type"),
    "by_type": ("by", "type"),
    "bh_type_req": ("bh", "type+requirement"),
    "bh_pooled": ("bh", "none"),
}
BASELINES = ["argmax", "argmax+check", "threshold"]


def split_docs(docs: list[str], seed: int, cal_frac: float = 0.5) -> tuple[set[str], set[str]]:
    rng = random.Random(seed)
    d = sorted(docs)
    rng.shuffle(d)
    k = int(round(len(d) * cal_frac))
    return set(d[:k]), set(d[k:])


def _agg(runs: list[dict], alpha: float | None) -> dict:
    out = {}
    for t in ("all", "noncompliance", "gap"):
        fdp = [r[t]["fdp"] for r in runs]
        shown = [r[t]["shown"] for r in runs]
        kept = [r[t]["kept"] for r in runs]
        issues = [r[t]["issues"] for r in runs]
        row = {
            "fdp_mean": sum(fdp) / len(fdp),
            "fdp_p90": percentile(fdp, 0.90),
            "fdp_p95": percentile(fdp, 0.95),
            "fdp_p05": percentile(fdp, 0.05),
            "shown_mean": sum(shown) / len(shown),
            "kept_mean": sum(kept) / len(kept),
            "issues_mean": sum(issues) / len(issues),
            "recall_mean": sum(k / i for k, i in zip(kept, issues) if i) / len(runs),
            "false_mean": sum(r[t]["false"] for r in runs) / len(runs),
        }
        if alpha is not None:
            row["share_within_alpha"] = sum(1 for f in fdp if f <= alpha) / len(fdp)
            row["share_within_alpha_plus_2pt"] = sum(1 for f in fdp if f <= alpha + 0.02) / len(fdp)
        out[t] = row
    return out


def evaluate(pred: dict, n_splits: int = 200, seed: int = 0) -> dict:
    cands = [candidate(r) for r in pred["records"]]
    docs = sorted({c.doc for c in cands})
    by_doc: dict[str, list[Candidate]] = {}
    for c in cands:
        by_doc.setdefault(c.doc, []).append(c)

    runs = {m: {a: [] for a in ALPHAS} for m in METHODS}
    base_runs = {b: [] for b in BASELINES}
    for s in range(n_splits):
        cal_docs, test_docs = split_docs(docs, seed + s)
        cal = [c for d in sorted(cal_docs) for c in by_doc[d]]
        test = [c for d in sorted(test_docs) for c in by_doc[d]]
        for m, (method, group_by) in METHODS.items():
            for a in ALPHAS:
                sel, _, _ = select(cal, test, a, group_by=group_by, method=method)
                runs[m][a].append(summarise(test, sel))
        for b in BASELINES:
            base_runs[b].append(summarise(test, baseline(test, b)))

    result = {
        "n_splits": n_splits,
        "n_docs": len(docs),
        "n_pairs": len(cands),
        "alphas": ALPHAS,
        "methods": {m: {f"{a:.2f}": _agg(runs[m][a], a) for a in ALPHAS} for m in METHODS},
        "baselines": {b: _agg(base_runs[b], None) for b in BASELINES},
        "accuracy": _accuracy(pred),
        "check": _check_stats(cands),
        "label_counts": {c: sum(1 for x in cands if x.gold == c) for c in CLASSES},
    }
    return result


def _accuracy(pred: dict) -> dict:
    by_doc: dict[str, list[tuple[str, str]]] = {}
    for r in pred["records"]:
        guess = max(r["probs"], key=r["probs"].get)
        by_doc.setdefault(r["doc"], []).append((r["gold"], guess))
    groups = list(by_doc.values())
    flat = [x for g in groups for x in g]
    correct = sum(1 for g, p in flat if g == p)

    def acc(gs):
        f = [x for g in gs for x in g]
        return sum(1 for a, b in f if a == b) / len(f)

    per_class = {}
    for c in CLASSES:
        tp = sum(1 for g, p in flat if g == c and p == c)
        fp = sum(1 for g, p in flat if g != c and p == c)
        fn = sum(1 for g, p in flat if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
    return {
        "accuracy": correct / len(flat),
        "wilson95": wilson(correct, len(flat)),
        "doc_bootstrap95": bootstrap_ci(groups, acc, 1000),
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(CLASSES),
        "per_class": per_class,
        "n": len(flat),
    }


def _check_stats(cands: list[Candidate]) -> dict:
    flagged = [c for c in cands if c.argmax_flag]
    failed = [c for c in flagged if not c.check]
    passed = [c for c in flagged if c.check]
    return {
        "argmax_findings": len(flagged),
        "failed_check": len(failed),
        "false_rate_failed": (sum(c.null for c in failed) / len(failed)) if failed else 0.0,
        "false_rate_failed_ci": wilson(sum(c.null for c in failed), len(failed)),
        "false_rate_passed": (sum(c.null for c in passed) / len(passed)) if passed else 0.0,
        "true_findings_dropped": sum(1 for c in failed if not c.null),
    }


def representative_seed(cands: list[Candidate], alpha: float = 0.10, n_splits: int = 200) -> int:
    """The split whose false-flag rate at alpha is the median over n_splits (not a lucky one)."""
    docs = sorted({c.doc for c in cands})
    fdps = []
    for s in range(n_splits):
        cal_docs, test_docs = split_docs(docs, s)
        cal = [c for c in cands if c.doc in cal_docs]
        test = [c for c in cands if c.doc in test_docs]
        sel, _, _ = select(cal, test, alpha, method=MAIN_METHOD)
        fdps.append((summarise(test, sel)["all"]["fdp"], s))
    fdps.sort()
    return fdps[len(fdps) // 2][1]


def demo_split(pred: dict, alpha: float = 0.10, seed: int | None = None) -> dict:
    """One concrete split for the report: every test finding with its p-value and q-value."""
    cands = [candidate(r) for r in pred["records"]]
    docs = sorted({c.doc for c in cands})
    if seed is None:
        seed = representative_seed(cands, alpha)
    cal_docs, test_docs = split_docs(docs, seed)
    cal = [c for c in cands if c.doc in cal_docs]
    test = [c for c in cands if c.doc in test_docs]
    sel, p, q = select(cal, test, alpha, method=MAIN_METHOD)
    s = summarise(test, sel)
    base = summarise(test, baseline(test, "argmax"))
    return {
        "seed": seed,
        "alpha": alpha,
        "n_cal_docs": len(cal_docs),
        "n_test_docs": len(test_docs),
        "n_cal_findings": len(cal),
        "calibrated": s,
        "calibrated_fdp_wilson": wilson(s["all"]["false"], s["all"]["shown"]),
        "argmax": base,
        "argmax_fdp_wilson": wilson(base["all"]["false"], base["all"]["shown"]),
        "test": [
            {
                "doc": c.doc, "rid": c.rid, "type": c.type, "raw": round(c.raw, 4), "check": c.check,
                "argmax": c.argmax_flag, "gold": c.gold, "p": round(p[i], 6), "q": round(q[i], 6),
            }
            for i, c in enumerate(test)
        ],
        "misses": [
            {"doc": test[i].doc, "rid": test[i].rid, "type": test[i].type, "gold": test[i].gold, "q": round(q[i], 4)}
            for i in sel if test[i].null
        ],
    }


def main(pred_path: str, out_path: str, n_splits: int = 200) -> dict:
    with open(pred_path, encoding="utf-8") as fh:
        pred = json.load(fh)
    res = evaluate(pred, n_splits)
    res["demo_split"] = demo_split(pred)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res
