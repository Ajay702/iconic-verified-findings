"""flagcap: a verification layer that puts a statistical cap on false flags.

Pipeline for every (document, requirement) pair:
  evidence.py   rank candidate sentences for the requirement
  verdict.py    three-way verdict (complies / non-compliance / gap) from the top sentences
  check.py      evidence check: does the cited text actually support the finding?
  conformal.py  conformal p-values against a labelled calibration set + Benjamini-Hochberg
  findings.py   assemble the findings report (shown vs. low-confidence tray)

Only the Python 3 standard library is used.
"""

__version__ = "0.1.0"
