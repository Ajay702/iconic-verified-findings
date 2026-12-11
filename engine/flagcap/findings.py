"""Turn pair predictions into candidate findings, calibrate them, and select what to show.

Each (document, requirement) pair yields one candidate finding:
  type   = the more likely issue type, noncompliance or gap
  raw    = P(type) from the verdict model
  conf   = P(finding correct) from the confidence scorer (confidence.py)
  check  = evidence check result for that type
  score  = conf if the evidence check passes, conf - 1 otherwise (bottom of the ranking)

The layer only verifies findings it is given: pairs the classifier did not flag are not
candidates, in calibration or in review. That filter is a fixed function of the inputs, so
calibration and review findings stay exchangeable and the guarantee is unchanged.
  null   = gold label != type  (only known for calibration / evaluation)

Baselines that ship findings without calibration:
  argmax     flag when the verdict argmax is an issue type (what a plain classifier shows)
  threshold  flag when P(type) >= 0.5
"""

from __future__ import annotations

from dataclasses import dataclass

from .conformal import benjamini_hochberg, bh_qvalues, conformal_pvalues


@dataclass
class Candidate:
    doc: str
    rid: str
    type: str
    raw: float
    check: bool
    score: float
    argmax_flag: bool
    gold: str

    @property
    def null(self) -> bool:
        return self.gold != self.type


def issue_type(probs: dict[str, float]) -> str:
    return "noncompliance" if probs["noncompliance"] >= probs["gap"] else "gap"


def candidate(rec: dict) -> Candidate:
    p = rec["probs"]
    t = issue_type(p)
    ok = bool(rec["check"][t])
    raw = float(p[t])
    conf = float(rec["conf"])
    flagged = max(p, key=p.get) != "complies"
    score = conf if ok else conf - 1.0
    return Candidate(
        doc=rec["doc"],
        rid=rec["rid"],
        type=t,
        raw=raw,
        check=ok,
        score=score,
        argmax_flag=flagged,
        gold=rec["gold"],
    )


def group_key(c: Candidate, group_by: str):
    if group_by == "none":
        return 0
    if group_by == "type":
        return c.type
    if group_by == "type+requirement":
        return (c.type, c.rid)
    raise ValueError(group_by)


def pvalues(cal: list[Candidate], test: list[Candidate], group_by: str = "type") -> list[float]:
    return conformal_pvalues(
        [c.score for c in cal],
        [c.null for c in cal],
        [c.score for c in test],
        [group_key(c, group_by) for c in cal],
        [group_key(c, group_by) for c in test],
    )


def select(cal: list[Candidate], test: list[Candidate], alpha: float, group_by: str = "type", method: str = "bh"):
    """Return (selected indices, p-values, q-values) for the test findings.

    method 'bh'          one BH pass over all findings: caps the overall false-flag rate
    method 'by'          Benjamini-Yekutieli: valid under any dependence, more conservative
    method 'bh_per_type' a separate BH pass per issue type: caps each type's rate on its own
    """
    cal = [c for c in cal if c.argmax_flag]
    live = [i for i, c in enumerate(test) if c.argmax_flag]
    p_live = pvalues(cal, [test[i] for i in live], group_by)
    p = [1.0] * len(test)
    q = [1.0] * len(test)
    for i, pi in zip(live, p_live):
        p[i] = pi
    groups = [("noncompliance",), ("gap",)] if method == "bh_per_type" else [("noncompliance", "gap")]
    dep = "arbitrary" if method == "by" else "prds"
    sel: list[int] = []
    for types in groups:
        idx = [i for i in live if test[i].type in types]
        sub = [p[i] for i in idx]
        sel.extend(idx[j] for j in benjamini_hochberg(sub, alpha, dependence=dep))
        for j, qj in zip(idx, bh_qvalues(sub)):
            q[j] = qj
    return sorted(sel), p, q


def summarise(test: list[Candidate], selected: list[int]) -> dict:
    """Shown, false flags, false-flag rate and true issues kept, overall and per type."""
    chosen = [test[i] for i in selected]
    out = {}
    for t in ("all", "noncompliance", "gap"):
        sub = [c for c in chosen if t == "all" or c.type == t]
        issues = sum(1 for c in test if (c.gold == t if t != "all" else c.gold != "complies"))
        false = sum(1 for c in sub if c.null)
        out[t] = {
            "shown": len(sub),
            "false": false,
            "fdp": false / len(sub) if sub else 0.0,
            "kept": len(sub) - false,
            "issues": issues,
        }
    return out


def baseline(test: list[Candidate], kind: str) -> list[int]:
    if kind == "argmax":
        return [i for i, c in enumerate(test) if c.argmax_flag]
    if kind == "argmax+check":
        return [i for i, c in enumerate(test) if c.argmax_flag and c.check]
    if kind == "threshold":
        return [i for i, c in enumerate(test) if c.raw >= 0.5]
    raise ValueError(kind)
