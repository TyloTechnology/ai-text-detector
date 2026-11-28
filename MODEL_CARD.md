# Model card — Tylo AI text detector

An ensemble for estimating whether a document was AI-generated, built from two
open detector models combined with a single calibrated threshold. This card
describes the model composition, measured performance, and limitations.
See also the full evaluation record in `reports/calibration-report.json`.

## Model details

| Component | Source | Pinned revision | Upstream license |
|---|---|---|---|
| Desklib detector | desklib/ai-text-detector-v1.01 | `5fdea974cd4287c61674951ec78803aa274e2fb7` | MIT (card); base microsoft/deberta-v3-large: MIT © Microsoft Corporation |
| Vanguard detector | ShantanuT01/vanguard-ai-text-detector | `823061be63b90f2b42f64ac1e1f82772e872533b` | MIT (card, author's delta); base answerdotai/ModernBERT-large: **Apache-2.0** (Answer.AI, LightOn, and friends) |

- Combination: standardized per-classifier logits are averaged, then mapped to
  a document probability by one-dimensional Platt scaling
  (`owenizer_detector/calibration.json`, fitted 2026-10-27).
- Input: document text. Output: `Human-written` / `AI-generated` / `Mixed`
  verdict, a document probability, and per-sentence probabilities used for
  revision highlights.
- Inference: CPU by default (opt-in CUDA placement exists and is not GPU-benchmarked).

## Measured performance (internal, retrospective evaluation)

From `reports/calibration-report.json`. Document-level only.

- **Held-out hash split** (n = 149: 103 human-labeled, 46 AI-labeled):
  AUROC 0.989; at the deployed threshold, 42/46 AI documents flagged
  (91.3% true-positive rate) and 0/103 human documents falsely flagged.
- **Leave-one-source-out** (n = 796: 538 human, 258 AI): AUROC 0.990;
  pooled document false-positive rate 3.35% (18/538); true-positive rate
  93.4%. The hardest held-out student source reached 8.5% false positives
  (17 of 200 documents).
- **In-sample fit diagnostics** (not held out): document AUROC 0.994,
  window AUROC 0.962, mixed-sentence AUROC 0.930.

Zero observed false positives in 103 held-out human documents does **not**
establish a zero population false-positive rate. Sentence highlights were
**not** separately evaluated; document-level performance does not establish
sentence-level accuracy.

## Intended use

Statistical AI-text estimation to support writing and revision workflows,
including the hosted demo at https://tylo.technology/detect. Suitable for
self-hosted, CPU-only, offline inference.

## Out-of-scope and limitations

- Not proof of authorship. Scores are calibrated estimates for the labeled
  distribution of the evaluation corpus, not ground truth.
- Must not be used as the sole basis for academic penalties, employment
  decisions, or other high-stakes judgments (the Vanguard authors state the
  same restriction; Tylo adopts it).
- Unsupported inputs: very short texts, heavily obfuscated or cross-domain
  text, and languages beyond the training distribution may perform poorly.
- False positives and false negatives occur; per-source rates vary
  (3.35% pooled LOSO, 8.5% hardest source).
- A Markdown heading directly adjoining prose without a blank line can merge
  prose into the heading for sentence highlighting (document classification
  still receives the full text).

## License and attribution

This repository (Tylo's original code, calibration, and scripts) is licensed
under the Apache License 2.0, Copyright 2026 Tylo (tylo.technology) — see
[LICENSE](LICENSE).

Model weights are NOT included in this repository and are downloaded at
install time from the Hugging Face Hub at the pinned revisions above.
Redistribution of the Vanguard weights requires the Apache-2.0 license copy,
the changed-files notice, and the retained attributions in
[NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Please cite: Thorat (Team DACTYL at PAN 2026, see
[DATA_LICENSES.md](DATA_LICENSES.md)) and Warner et al., "Smarter, Better,
Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient,
and Long Context Finetuning and Inference" (arXiv:2412.13663).
