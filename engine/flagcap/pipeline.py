"""Train on ContractNLI train, predict every (document, requirement) pair of dev + test.

Steps
  1. BM25 IDF from train sentences.
  2. Cross-fitting: 5 folds over train documents -> out-of-fold evidence scores.
  3. Verdict model and evidence-check thresholds fitted on those out-of-fold scores.
  4. Nested cross-fitting of the verdict model -> out-of-fold verdicts on train, used to fit
     the finding-confidence scorer (confidence.py).
  5. Final evidence ranker on all train documents; score dev + test.
  6. Write one record per pair (probabilities, cited sentences, check results, gold label)
     plus evidence-ranking metrics against the gold spans.

Dev and test documents are never used for training: they form the pool from which the
evaluation draws calibration / test splits.
"""

from __future__ import annotations

import json
import time

from .bm25 import BM25
from .check import EvidenceCheck
from .confidence import ConfidenceModel, finding_features
from .data import CLASSES, ISSUE_TYPES, load_all
from .evidence import EvidenceRanker, bm25_scores, top_k
from .findings import issue_type
from .metrics import average_precision, bootstrap_ci, precision_recall_at_k
from .verdict import VerdictModel

N_FOLDS = 5
CITE_K = 3


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def run(out_path: str, seed: int = 0) -> dict:
    t0 = time.time()
    train, dev, test, reqs = load_all()
    pool = dev + test
    _log(f"loaded {len(train)} train, {len(pool)} dev+test documents, {len(reqs)} requirements", t0)

    bm25 = BM25().fit_idf(s for d in train for s in d.sentences)

    def ranker() -> EvidenceRanker:
        r = EvidenceRanker(reqs, seed=seed)
        r.bm25 = bm25
        return r

    tr_feats = ranker().featurise(train)
    oof: list[dict] = [None] * len(train)  # type: ignore[list-item]
    for f in range(N_FOLDS):
        fit_idx = [i for i in range(len(train)) if i % N_FOLDS != f]
        out_idx = [i for i in range(len(train)) if i % N_FOLDS == f]
        rk = ranker().fit([train[i] for i in fit_idx], [tr_feats[i] for i in fit_idx])
        for i, sc in zip(out_idx, rk.score_all([tr_feats[i] for i in out_idx])):
            oof[i] = sc
        _log(f"cross-fit fold {f + 1}/{N_FOLDS}", t0)

    verdict = VerdictModel(reqs, seed=seed).fit(train, oof)
    _log("verdict model trained on out-of-fold evidence scores", t0)
    check = EvidenceCheck.fit(train, oof, reqs)

    conf_rows = []
    for f in range(N_FOLDS):
        fit_idx = [i for i in range(len(train)) if i % N_FOLDS != f]
        vm = VerdictModel(reqs, seed=seed).fit([train[i] for i in fit_idx], [oof[i] for i in fit_idx])
        for i in range(f, len(train), N_FOLDS):
            for r in reqs:
                s = oof[i][r.rid]
                probs = vm.predict(train[i], r.rid, s)
                t = issue_type(probs)
                x = finding_features(t, r.rid, probs, sorted(s, reverse=True)[:2], check.passes(t, r.rid, s))
                conf_rows.append((x, train[i].labels[r.rid] == t))
        _log(f"nested verdict fold {f + 1}/{N_FOLDS}", t0)
    confidence = ConfidenceModel(seed=seed).fit(conf_rows)
    _log("confidence scorer trained on out-of-fold verdicts", t0)

    final = ranker().fit(train, tr_feats)
    pool_feats = final.featurise(pool)
    ev = final.score_all(pool_feats)
    base = bm25_scores(pool_feats, reqs)
    _log("final ranker trained; dev+test scored", t0)

    records = []
    ev_rows = []  # (doc index, ap_learned, ap_bm25, p@k..., r@k...)
    for di, (d, sc, bsc) in enumerate(zip(pool, ev, base)):
        for r in reqs:
            s = sc[r.rid]
            probs = verdict.predict(d, r.rid, s)
            cited = top_k(s, CITE_K)
            t = issue_type(probs)
            conf = confidence.score(
                finding_features(t, r.rid, probs, sorted(s, reverse=True)[:2], check.passes(t, r.rid, s))
            )
            records.append(
                {
                    "doc": d.doc_id,
                    "rid": r.rid,
                    "gold": d.labels[r.rid],
                    "gold_evidence": d.evidence[r.rid],
                    "probs": {c: round(probs[c], 6) for c in CLASSES},
                    "cited": [[i, round(s[i], 4)] for i in cited],
                    "conf": round(conf, 6),
                    "max_ev": round(max(s), 4),
                    "check": {t: check.passes(t, r.rid, s) for t in ISSUE_TYPES},
                }
            )
            gold = set(d.evidence[r.rid])
            if d.labels[r.rid] != "gap" and gold:
                rl = top_k(s, len(s))
                rb = top_k(bsc[r.rid], len(s))
                row = {"doc": di, "ap": average_precision(rl, gold), "ap_bm25": average_precision(rb, gold)}
                for k in (1, 3, 5):
                    row[f"p{k}"], row[f"r{k}"] = precision_recall_at_k(rl, gold, k)
                    row[f"p{k}_bm25"], row[f"r{k}_bm25"] = precision_recall_at_k(rb, gold, k)
                ev_rows.append(row)

    evidence_eval = _evidence_summary(ev_rows, len(pool))
    _log(f"evidence mAP {evidence_eval['learned']['map']:.3f} vs BM25 {evidence_eval['bm25']['map']:.3f}", t0)

    out = {
        "requirements": [{"rid": r.rid, "title": r.title, "text": r.text} for r in reqs],
        "documents": [{"doc": d.doc_id, "file_name": d.file_name, "n_sentences": len(d.spans)} for d in pool],
        "check": check.to_json(),
        "records": records,
        "evidence_eval": evidence_eval,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    _log(f"wrote {len(records)} pair predictions to {out_path}", t0)
    return out


def _evidence_summary(rows: list[dict], n_docs: int) -> dict:
    by_doc: dict[int, list[dict]] = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    groups = list(by_doc.values())

    def mean(key):
        def f(gs):
            flat = [r[key] for g in gs for r in g]
            return sum(flat) / len(flat)
        return f

    out = {"n_pairs": len(rows), "n_docs": len(groups)}
    for name, suf in (("learned", ""), ("bm25", "_bm25")):
        m = {"map": mean("ap" + suf)(groups), "map_ci": bootstrap_ci(groups, mean("ap" + suf), 500)}
        for k in (1, 3, 5):
            p = mean(f"p{k}{suf}")(groups)
            rc = mean(f"r{k}{suf}")(groups)
            m[f"p@{k}"], m[f"r@{k}"] = p, rc
            m[f"f1@{k}"] = 2 * p * rc / (p + rc) if p + rc else 0.0
        out[name] = m
    return out
