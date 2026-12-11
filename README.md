# Findings with a guaranteed false-flag rate

A verification layer for requirement-vs-document reviews: pick a risk budget α, and on average at most α of the findings you show are false flags. Every finding cites its sentences. **Unofficial demo for Iconic (iconic.works), built only from public information.** It is not affiliated with Iconic.

**The problem.** Iconic surfaces "contradictions, gaps, non-compliance, and risks" ([iconic.works](https://iconic.works)), and engineers keep the final decision. Flags that are often wrong teach reviewers to skim. Practitioners put the breaking point at about 30% false positives ([Augment Code](https://www.augmentcode.com/guides/ai-code-review-accuracy)), and uncalibrated retrieval-augmented pipelines run at 28–31% ([ICML 2026](https://icml.cc/virtual/2026/poster/64935)). Today nothing lets you tell an asset owner "at most 1 in 10 of these findings is wrong".

**What the demo shows** (`npm install && npm run dev`, then open http://localhost:5173):

1. A plain classifier's flags against the same flags behind the cap, on 92 held-out contracts.
2. One contract, live. Drag α, and findings move between *shown* and a *low-confidence tray*. Cited sentences are highlighted, and ground truth can be revealed.
3. Measured false-flag rate against α over 200 random splits, per finding type, evidence quality, and the misses.

## Results (ContractNLI, 184 held-out NDAs × 17 requirements, 200 calibration/test splits)

| α | Real false-flag rate (mean) | 90th pct | True issues kept |
|---|---|---|---|
| 0.05 | 4.9% | 7.4% | 251 / 821 |
| 0.10 | 9.9% | 12.5% | 425 / 821 |
| 0.20 | 15.4% | 16.9% | 568 / 821 |
| no cap (classifier argmax) | 19.9% | – | 618 / 821 |

- **Per type.** Non-compliance flags from the classifier are 39.8% false. With a separate cap they run at 3.3% at α = 0.10, but only 6 of 158 are kept. Gaps: 9.7%, with 419 of 664 kept.
- **Evidence.** Ranking mAP is 0.774 (95% CI 0.755–0.793) against 0.427 for BM25. The evidence check sent 96 raw flags to the tray. 36% of those were false (Wilson 95% CI 28–46%), against 19% for flags that passed.
- **Verdict.** 3-way accuracy is 81.7% (document bootstrap CI 80.2–83.0%). For context, published zero-shot LLM results are 70.5–72.9%.
- **The guarantee is on average.** About half of single splits land at or under α, and 85% land within α + 2 points. Benjamini–Yekutieli gives a dependence-free bound but keeps almost nothing (18 issues at α = 0.10).

## How it works (`engine/flagcap`, Python 3 standard library only)

| Module | Role |
|---|---|
| `evidence.py` | Per-requirement logistic ranker over hashed n-grams with negation scope, plus BM25 and position features. Picks the cited sentences. |
| `verdict.py` | 3-way verdict (complies / non-compliance / gap) from the top-3 sentences and pooled scores. Trained on out-of-fold evidence (cross-fitting). |
| `confidence.py` | Learns P(finding correct) from nested out-of-fold verdicts. The verdict's own probabilities saturate at 1.0, so they rank mistakes badly. |
| `check.py` | A non-compliance finding must cite a sentence on the topic; a gap fails if a sentence clearly addresses the requirement. A failed check sends the finding to the tray. |
| `conformal.py` | Conformal p-values `(1 + #{false calibration findings scoring ≥ s}) / (n + 1)` (Jin & Candès 2023), then Benjamini–Hochberg or –Yekutieli. |
| `findings.py`, `evaluate.py`, `gate.py` | Per-type selection, the 200-split evaluation, and the CI gate. |

Every score is a fixed function of the inputs, applied the same way to calibration and review, which is what makes the finite-sample bound valid. The layer only verifies flags it is given; it never adds one.

```
make check     # 24 unit tests + re-run 200-split evaluation + gate (fails if mean rate > α + 1pt or p90 > α + 4pt) + UI build
make all       # retrain from scratch (~2.5 min), evaluate, export the report
PYTHONPATH=engine python3 -m flagcap findings --doc dev-16 --alpha 0.1   # terminal findings report
```

## How it would plug into Iconic

The layer sits after finding generation. It takes any model's finding, score and cited passages, and returns shown or tray, a p-value and the evidence check. Engineers' accept and reject decisions on past reviews become the calibration labels. Each project type or blueprint gets its own calibration set, so each reviewed project tightens the next guarantee. Reports state α and the expected number of false flags.

## Honest limits

- The guarantee assumes new documents are exchangeable with the calibration set. Pairs within a contract are correlated; splits are by contract, and the repeated splits show the cap holds. A stricter Mondrian variant (per type × requirement) is in `evaluate.py`.
- NDAs and fixed hypotheses stand in for tenders and owner checklists. The engine is domain-agnostic; the trained models are not.
- The scorer is a small linear model, below fine-tuned transformers. A stronger scorer, such as an LLM verifier behind the same interface, is the way to keep more non-compliance findings at tight α. No LLM was used here.

## Data

ContractNLI by Yuta Koreeda and Christopher D. Manning (Findings of EMNLP 2021), CC BY 4.0, from the official page https://stanfordnlp.github.io/contract-nli/. Licence and terms are in `data/raw/contract-nli/`, details in `data/ATTRIBUTION.md`. Code: MIT.
