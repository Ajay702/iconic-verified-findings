"""Command line: python -m flagcap <command>

  train      train on ContractNLI train, predict dev + test  -> results/predictions.json
  evaluate   200 random calibration/test splits               -> results/eval.json
  gate       fail (exit 1) if the false-flag rate exceeds alpha
  report     export the web report data                       -> web/src/data/report.json
  findings   print the findings report for one contract of the demo split
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PRED = os.path.join(ROOT, "results", "predictions.json")
EVAL = os.path.join(ROOT, "results", "eval.json")
REPORT = os.path.join(ROOT, "web", "src", "data", "report.json")


def _findings(doc: str | None, alpha: float) -> int:
    from .data import load_all
    from .evaluate import MAIN_METHOD, split_docs
    from .findings import candidate, select

    with open(PRED, encoding="utf-8") as fh:
        pred = json.load(fh)
    cands = [candidate(r) for r in pred["records"]]
    cal_docs, test_docs = split_docs(sorted({c.doc for c in cands}), 0)
    cal = [c for c in cands if c.doc in cal_docs]
    test = [c for c in cands if c.doc in test_docs]
    sel, p, q = select(cal, test, alpha, method=MAIN_METHOD)
    doc = doc or sorted(test_docs)[0]
    if doc not in test_docs:
        print(f"{doc} is not in the test half of the demo split. Try one of: {', '.join(sorted(test_docs)[:8])} ...")
        return 2
    _, dev, tst, reqs = load_all()
    d = {x.doc_id: x for x in dev + tst}[doc]
    title = {r.rid: r.title for r in reqs}
    rec = {(r["doc"], r["rid"]): r for r in pred["records"]}
    chosen = set(sel)
    shown = [i for i, c in enumerate(test) if c.doc == doc and i in chosen]
    tray = [i for i, c in enumerate(test) if c.doc == doc and i not in chosen and c.argmax_flag]
    n_shown = len(chosen)
    print(f"{d.file_name}  ({doc})")
    print(f"alpha = {alpha:.2f}: across the {len(test_docs)} test contracts, {n_shown} findings are shown; "
          f"expected false flags <= {alpha * n_shown:.0f}")
    for label, idx in (("Shown", shown), ("Low-confidence tray", tray)):
        print(f"\n{label} ({len(idx)})")
        for i in idx:
            c = test[i]
            print(f"  [{c.type:13s}] {title[c.rid]}  p={p[i]:.4f}  q={q[i]:.3f}  gold={c.gold}"
                  + ("" if c.check else "  (failed evidence check)"))
            for si, s in rec[(doc, c.rid)]["cited"][:2]:
                print(textwrap.indent(textwrap.fill(f"#{si} ({s:.2f}) {d.sentence(si).strip()}", 96), "      "))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flagcap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "evaluate", "gate", "report", "findings"])
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--doc", default=None)
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    if a.command == "train":
        from .pipeline import run
        run(PRED)
    elif a.command == "evaluate":
        from .evaluate import main as ev
        ev(PRED, EVAL, a.splits)
        print(f"wrote {EVAL}")
    elif a.command == "gate":
        from .gate import main as g
        return g(EVAL)
    elif a.command == "report":
        from .report import export
        os.makedirs(os.path.dirname(REPORT), exist_ok=True)
        out = export(PRED, EVAL, REPORT)
        print(f"wrote {REPORT} ({len(out['featured'])} featured contracts)")
    elif a.command == "findings":
        return _findings(a.doc, a.alpha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
