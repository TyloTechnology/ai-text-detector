# Benchmarks

**Scope.** Post-hoc, document-level diagnostics over the calibration cohort,
produced on 2026-10-27 and independently recomputed on 2026-11-28 (the
recomputation matches the published report field-for-field). These numbers are
**not** a prospective holdout, **not** sentence-level validation, **not**
production-verdict rates, and **not** proof of authorship. Full methodology:
[docs/EVALUATION.md](../docs/EVALUATION.md). Machine-readable copies:
[metrics.json](metrics.json) (includes ROC points and per-source details) and
[metrics.csv](metrics.csv). The raw published record is
[calibration-report.json](calibration-report.json).

## Held-out evaluation (hash split)

A deterministic content-hash split (SHA-256 of normalized text, first 64 bits
mod 5 == 0) selects 149 documents the calibration fit never saw: 103
human-labeled, 46 AI-labeled. The calibration recipe (standardization,
Platt scaling, both thresholds) is refit on the other 647 documents.

| Measure | Result | Wilson 95% CI |
|---|---|---|
| Documents | 149 (103 human, 46 AI) | — |
| AUROC | 0.989 | — |
| AI documents flagged (true positives) | 42 of 46 = 91.3% | 79.7% – 96.6% |
| Human documents falsely flagged | 0 of 103 = 0.0% | 0.0% – 3.6% |
| Human documents recognized | 103 of 103 = 100% | 96.4% – 100% |

Confusion matrix (rows = true label, columns = flagged AI / not flagged):
AI 42 / 4, human 0 / 103.

**Zero observed false positives in 103 documents is not evidence of a zero
population false-positive rate** — the 95% CI's upper bound is 3.6%, and the
rule-of-three upper bound is ≈2.9%.

## Leave-one-source-out evaluation (n = 796)

20 folds, one per source. Each fold leaves its source out, refits the entire
recipe on the remaining documents, and predicts the left-out source against
**its own fold's thresholds** (fully out-of-sample).

| Measure | Result | Wilson 95% CI |
|---|---|---|
| Documents | 796 (538 human, 258 AI) | — |
| AUROC | 0.990 | — |
| Pooled document false-positive rate | **18 of 538 = 3.35%** | 2.13% – 5.23% |
| True-positive rate | 241 of 258 = 93.4% | 89.7% – 95.8% |
| Human documents recognized | 518 of 538 = 96.3% | 94.3% – 97.6% |

Confusion matrix (rows = true label): AI 241 / 17, human 18 / 520.

### Per-source false-positive rates (human sources)

The pooled 18 false positives concentrate in one source. **8.5% is the
hardest single held-out source, not the pooled rate.**

| Source | False positives | Rate | Wilson 95% CI |
|---|---|---|---|
| `persuade_student` (US grades 6–12 essays) | 17 of 200 | **8.5%** | 5.37% – 13.19% |
| `wikipedia_pre2022` | 1 of 155 | 0.65% | 0.11% – 3.56% |
| `pmc_nonanglophone` | 0 of 183 | 0.0% | 0.0% – 2.06% |

For reference, under the single deployed threshold the pooled LOSO
false-positive rate would be 8/538 = 1.49%; the published 3.35% uses
per-fold thresholds, the honest out-of-sample convention.

## In-sample fit diagnostics (not held out)

| Measure | Value |
|---|---|
| Document AUROC | 0.994 |
| Window AUROC | 0.962 |
| Mixed-sentence AUROC | 0.930 (reuses calibration-parent texts; not independent) |

## Explicit limitations

- Sentence-level highlights were **not** separately evaluated.
- AI-source true-positive rates range 50%–100% across sources; the pooled
  numbers are dominated by the largest sources. Pooled ≠ macro-averaged.
- No paraphrase-level near-duplicate check exists beyond exact content
  hashes (0 exact duplicates).
- Production verdicts add sentence-window gates not benchmarked here.
- Scores are estimates for the labeled distribution described in
  `docs/EVALUATION.md`, not proof of authorship.
