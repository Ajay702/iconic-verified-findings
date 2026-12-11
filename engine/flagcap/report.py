"""Export everything the web report needs into one JSON file (web/src/data/report.json).

The report recomputes Benjamini-Hochberg in the browser from the exported conformal
p-values, so the alpha slider is live, not a set of pre-rendered states.
"""

from __future__ import annotations

import json

from .data import load_all
from .evaluate import ALPHAS, HEADLINE_ALPHAS, MAIN

N_FEATURED = 3


def _featured(demo: dict, records_by_key: dict, k: int = N_FEATURED) -> list[str]:
    """Pick test contracts that show every outcome: kept, held back, and a caught false flag."""
    by_doc: dict[str, list[dict]] = {}
    for f in demo["test"]:
        by_doc.setdefault(f["doc"], []).append(f)
    scored = []
    for doc, fs in by_doc.items():
        flags = [f for f in fs if f["argmax"]]
        if not 4 <= len(flags) <= 8:
            continue
        shown = [f for f in fs if f["q"] <= 0.10]
        caught = [f for f in flags if f["q"] > 0.10 and f["gold"] != f["type"]]
        kept_nc = [f for f in fs if f["type"] == "noncompliance" and f["gold"] == "noncompliance" and f["q"] <= 0.20]
        wrong_shown = [f for f in shown if f["gold"] != f["type"]]
        score = 3 * min(len(caught), 2) + 5 * min(len(kept_nc), 1) + min(len(shown), 4) - 4 * len(wrong_shown)
        if caught and shown:
            scored.append((score, doc))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [d for _, d in scored[:k]]


def export(pred_path: str, eval_path: str, out_path: str) -> dict:
    with open(pred_path, encoding="utf-8") as fh:
        pred = json.load(fh)
    with open(eval_path, encoding="utf-8") as fh:
        ev = json.load(fh)
    _, dev, test, reqs = load_all()
    docs = {d.doc_id: d for d in dev + test}
    req_by_id = {r.rid: r for r in reqs}
    rec_by_key = {(r["doc"], r["rid"]): r for r in pred["records"]}
    demo = ev["demo_split"]

    featured = []
    for doc_id in _featured(demo, rec_by_key):
        d = docs[doc_id]
        items = []
        for f in (x for x in demo["test"] if x["doc"] == doc_id):
            rec = rec_by_key[(doc_id, f["rid"])]
            cite_idx = [i for i, _ in rec["cited"]]
            items.append(
                {
                    "rid": f["rid"],
                    "type": f["type"],
                    "gold": f["gold"],
                    "argmax": f["argmax"],
                    "check": f["check"],
                    "probs": rec["probs"],
                    "conf": rec["conf"],
                    "p": f["p"],
                    "cited": [{"i": i, "score": s, "text": d.sentence(i).strip()} for i, s in rec["cited"]],
                    "gold_evidence": [
                        {"i": i, "text": d.sentence(i).strip()} for i in rec["gold_evidence"] if i not in cite_idx
                    ][:2],
                }
            )
        featured.append({"doc": doc_id, "file_name": d.file_name, "n_sentences": len(d.spans), "findings": items})

    def method_curve(m):
        rows = ev["methods"][m]
        return [
            {
                "alpha": a,
                **{f"{t}_{k}": rows[f"{a:.2f}"][t][k] for t in ("all", "noncompliance", "gap")
                   for k in ("fdp_mean", "fdp_p05", "fdp_p95", "kept_mean", "shown_mean", "issues_mean")},
                "share_within": rows[f"{a:.2f}"]["all"]["share_within_alpha"],
                "share_within_2pt": rows[f"{a:.2f}"]["all"]["share_within_alpha_plus_2pt"],
                "p90": rows[f"{a:.2f}"]["all"]["fdp_p90"],
            }
            for a in ALPHAS
        ]

    misses = [
        {**m, "title": req_by_id[m["rid"]].title, "file_name": docs[m["doc"]].file_name} for m in demo["misses"]
    ]
    out = {
        "requirements": [{"rid": r.rid, "title": r.title, "text": r.text} for r in reqs],
        "n_splits": ev["n_splits"],
        "n_docs": ev["n_docs"],
        "n_pairs": ev["n_pairs"],
        "label_counts": ev["label_counts"],
        "headline_alphas": HEADLINE_ALPHAS,
        "curves": {m: method_curve(m) for m in ev["methods"]},
        "main": MAIN,
        "baselines": ev["baselines"],
        "accuracy": ev["accuracy"],
        "check": ev["check"],
        "check_thresholds": pred["check"],
        "evidence": pred["evidence_eval"],
        "demo": {
            "seed": demo["seed"],
            "n_cal_docs": demo["n_cal_docs"],
            "n_test_docs": demo["n_test_docs"],
            "n_cal_findings": demo["n_cal_findings"],
            "findings": [
                {k: f[k] for k in ("doc", "rid", "type", "gold", "check", "p")} for f in demo["test"] if f["argmax"]
            ],
            "n_issues": sum(1 for f in demo["test"] if f["gold"] != "complies"),
            "misses": misses,
        },
        "featured": featured,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    return out
