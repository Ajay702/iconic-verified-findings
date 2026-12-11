"""CI gate: fail if the measured false-flag rate exceeds the promised alpha.

FDR control is a promise about the *average* false-flag rate, so the gate checks:
  * mean false-flag rate over the random splits <= alpha + MEAN_SLACK   (overall and per type)
  * 90th percentile of the overall false-flag rate <= alpha + P90_SLACK (split-to-split noise)
"""

from __future__ import annotations

import json
import sys

from .evaluate import HEADLINE_ALPHAS, MAIN

MEAN_SLACK = 0.01
TYPE_MEAN_SLACK = 0.02
P90_SLACK = 0.04


def gate(res: dict, method: str = MAIN) -> list[str]:
    failures = []
    for a in HEADLINE_ALPHAS:
        row = res["methods"][method][f"{a:.2f}"]
        m = row["all"]["fdp_mean"]
        p90 = row["all"]["fdp_p90"]
        status = "ok"
        if m > a + MEAN_SLACK:
            failures.append(f"alpha={a:.2f}: mean false-flag rate {m:.3f} > {a + MEAN_SLACK:.3f}")
            status = "FAIL"
        if p90 > a + P90_SLACK:
            failures.append(f"alpha={a:.2f}: 90th percentile {p90:.3f} > {a + P90_SLACK:.3f}")
            status = "FAIL"
        for t in ("noncompliance", "gap"):
            tm = row[t]["fdp_mean"]
            if tm > a + TYPE_MEAN_SLACK:
                failures.append(f"alpha={a:.2f}: {t} mean false-flag rate {tm:.3f} > {a + TYPE_MEAN_SLACK:.3f}")
                status = "FAIL"
        print(
            f"alpha={a:.2f}  mean={m:.3f}  p90={p90:.3f}  "
            f"noncompliance={row['noncompliance']['fdp_mean']:.3f}  gap={row['gap']['fdp_mean']:.3f}  "
            f"kept={row['all']['kept_mean']:.0f}/{row['all']['issues_mean']:.0f}  {status}"
        )
    return failures


def main(eval_path: str) -> int:
    with open(eval_path, encoding="utf-8") as fh:
        res = json.load(fh)
    failures = gate(res)
    for f in failures:
        print("FAIL", f, file=sys.stderr)
    print("gate: " + ("FAILED" if failures else f"passed over {res['n_splits']} splits"))
    return 1 if failures else 0
