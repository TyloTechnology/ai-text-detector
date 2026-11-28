# How the evaluation numbers were produced

This document explains the evaluation behind the numbers in the README and in
`reports/calibration-report.json`. It is a document-level, retrospective,
post-hoc evaluation of the detector as it was calibrated on 2026-10-27 — not a
prospective study, not sentence-level validation, and not a statement about
production verdict rates.

Every number here was independently recomputed from primary data on
2026-11-28 and matches the published calibration report field-for-field. The
recomputation is recorded in the initiative archive
(`coordination/seo-geo-initiative/evidence/03-VERIFIED-METRICS.md` and
`06-METHODOLOGY.md`); this file is the public, self-contained version.

## 1. Data and labels

The calibration corpus is built deterministically by `scripts/build_eval.py`
(seeded `random.Random(7)`), one JSON line per document:
`{"id", "label", "source", "genre", "text"}`. Labels are assigned by
construction from dataset provenance, not by human annotation:

| source | label | origin |
|---|---|---|
| `wikipedia_pre2022` | human | TextSight 2026, pre-ChatGPT Wikipedia |
| `pmc_nonanglophone` | human | TextSight 2026, non-Anglophone CC-BY PMC papers |
| `persuade_student` | human | PERSUADE 2.0 (US grades 6–12 student essays), 200 sampled, 150–900 words |
| `literature_pre1940` | human | public-domain literature — excluded from calibration |
| `beemo_human` | human | Beemo human answers — excluded from calibration |
| named 2026 models (gpt-4.1, gpt-oss-120b, qwen-3.8-27b, claude-haiku-4-5, claude-opus-5) | AI | TextSight 2026 generated set |
| `beemo_*` (11 open models), `beemo_gpt4o_rewrite` | AI | Beemo model outputs / GPT-4o edits |
| `claude-opus-5.5` | AI | essays written for this project |

Eligible cohort = 936 rows − 40 literature − 100 beemo_human = **796 documents:
538 human, 258 AI**. The three clean-human sources (`persuade_student`,
`pmc_nonanglophone`, `wikipedia_pre2022`) serve as the standardization
reference.

Duplicate policy: a content hash (SHA-256 of NFC-normalized,
whitespace-collapsed, casefolded text) is computed per document. Exact,
case-insensitive, or whitespace-only duplicate clusters: **0**. No
paraphrase-level near-duplicate check exists; common-prompt leakage between
AI and human sources is not proven absent (acknowledged limitation).

The evaluation data itself (including student writing) is **not
redistributed** — see `DATA_LICENSES.md`. The committed
`owenizer_detector/calibration.json` pins SHA-256 hashes of the inputs and
features, so anyone with access to the same corpora can verify a
reproduction.

## 2. Models and scores

Two classifiers produce one raw logit per document (higher = more AI-like):

- **desklib** — `desklib/ai-text-detector-v1.01` (DeBERTa-v3-large, RAID
  training), revision `5fdea974cd4287c61674951ec78803aa274e2fb7`.
- **vanguard** — `ShantanuT01/vanguard-ai-text-detector` (ModernBERT-large,
  DACTYL 2.0 + LLMTrace + MAGA-Bench), revision
  `823061be63b90f2b42f64ac1e1f82772e872533b`.

Both revisions are pinned in `owenizer_detector/models.py` and verified by
`scripts/fetch_models.py`. Long documents are split into token chunks within
each model's window and the chunk logits are length-weighted-averaged.
Binoculars features exist in the calibration artifacts but are **not** part
of the final score (`"binoculars": false`).

## 3. Calibration recipe (document level)

1. z-standardize each component logit with the mean/std (ddof=1) of the
   clean-human sources; `s` = unweighted mean of the two z-scores.
2. `p = sigmoid(a·s + b)` with (a, b) from one-dimensional logistic
   regression with balanced class weights (sklearn
   `LogisticRegression(class_weight="balanced")`) — i.e. balanced Platt
   scaling, fit on the training documents.
3. AI threshold `t_ai` = maximum over the clean-human sources of each
   source's 0.99 quantile of `p` (at most ~1% of each clean-human group
   flagged in-sample).
4. Human threshold `t_human` = min(0.05 quantile of `p` over AI docs, `t_ai`)
   (at most 5% of AI docs below it).

Deployed values (fit on all 796 documents): `t_ai = 0.725901204941852`,
`t_human = 0.5321910219530931`; Platt parameters are stored in
`owenizer_detector/calibration.json`. In-sample document AUROC = 0.9939
(published as 0.994). Calibrated probabilities are fit diagnostics over this
labeled distribution — they do not by themselves establish real-world
probability calibration.

## 4. Hash holdout (n = 149)

- Content hash = SHA-256 of NFC-normalized, whitespace-collapsed, casefolded
  text.
- Holdout = documents whose hash's **first 64 bits mod 5 == 0** → 149
  documents (103 human, 46 AI). The split depends only on text content, not
  on labels or scores, so it cannot have been tuned against labels.
- The recipe (standardization, Platt, and both thresholds) is refit on the
  other 647 documents, then the 149 are predicted.

Results at the refit thresholds (AI 0.7038838248, Human 0.5421519375):

| Metric | Value |
|---|---|
| AUROC | 0.9894470240607851 |
| False positives | 0 of 103 human documents |
| True positives | 42 of 46 AI documents (91.3%) |
| Human documents recognized | 103 of 103 |
| Brier / log loss | 0.0233 / 0.0933 |

Wilson 95% CIs: TPR 79.7%–96.6%; FPR 0.0%–3.6% (rule-of-three upper bound
≈2.9%). **Zero observed false positives in 103 documents is not evidence of
a zero population false-positive rate.**

## 5. Leave-one-source-out (LOSO, n = 796)

- 20 folds, one per source. Each fold leaves its source out (also excluding
  any training document whose content hash matches a held-out document),
  refits the entire recipe, and predicts the left-out source.
- Each prediction is judged by **its own fold's thresholds** — fully
  out-of-sample.
- Pooled results over all 796 predictions:

| Metric | Value |
|---|---|
| AUROC | 0.9900507189994525 |
| Pooled document false-positive rate | **18/538 = 3.35%** (Wilson 95% CI 2.13%–5.23%) |
| True-positive rate | 241/258 = 93.4% |
| Human documents recognized | 518/538 = 96.3% |

### The per-source accounting (18/538 vs 8.5%)

The pooled 18 false positives come from only two human sources:

| source | false positives | rate (Wilson 95% CI) |
|---|---|---|
| `persuade_student` | **17 of 200 = 8.5%** | 5.37%–13.19% |
| `wikipedia_pre2022` | 1 of 155 = 0.65% | 0.11%–3.56% |
| `pmc_nonanglophone` | 0 of 183 = 0.0% | 0.0%–2.06% |

So **8.5% is the hardest single held-out source**, not 18/538. The pooled
rate (3.35%) is dominated by the largest source; per-source rates range from
0% to 8.5% on the human side, and AI-source true-positive rates range from
50% to 100%. Pooled reporting is not macro-averaging; a macro average would
differ and is not published.

For reference: under the single deployed threshold (fit on all 796
documents) the pooled LOSO false-positive rate would be 8/538 = 1.49%. The
published 3.35% uses per-fold thresholds, which is the honest out-of-sample
convention.

## 6. What these numbers are not

- **Not sentence-level.** Sentence highlights were not separately evaluated.
  Document-level performance does not establish sentence-level accuracy, and
  short sentences carry little evidence on their own.
- **Not production-verdict rates.** The production pipeline adds two
  sentence-window gates on top of the document probability (see
  `owenizer_detector/pipeline.py`): "AI-generated" additionally requires the
  share of scored sentence-window words below p=0.2 to be under 25%, and
  "Human-written" additionally requires the share ≥ 0.8 to be under 25%.
  Those production verdicts are not benchmarked on this corpus.
- **Not a prospective holdout.** Both diagnostics are post-hoc over the
  calibration cohort and its hash split, as `reports/calibration-report.json`
  states in its `scope` fields.
- **Not proof of authorship.** Scores are calibrated estimates for the
  labeled distribution described above.

## 7. Reproducing and verifying

The full corpus build and fit chain ships in `scripts/`:

```bash
scripts/build_eval.py        # deterministic corpus assembly (seeded)
scripts/extract.py           # feature extraction
scripts/verify_calibration_run.py   # provenance verification
scripts/complete_calibration.py RUN --publish   # verify → fit → publish
```

Reproduction requires the original corpora (TextSight 2026, PERSUADE 2.0,
Beemo), which are **not redistributed here**; acquisition notes and licenses
are in `DATA_LICENSES.md`. The committed `owenizer_detector/calibration.json`
pins the input/feature SHA-256 hashes against which any third-party
reproduction can be checked. An independent reimplementation of the holdout
and LOSO resampling (pure NumPy/pandas/sklearn, no model inference) is
recorded in the initiative archive; it reproduces every published field
exactly.
