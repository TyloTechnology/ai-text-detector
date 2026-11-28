# Tylo AI text detector

A self-hosted, CPU-compatible AI text detector: a calibrated ensemble of two
Hugging Face models (Desklib and Vanguard) with a CLI and a streaming scorer.
It runs on CPU, needs no API key, and your text never leaves the machine.

This is the scoring core that powers the free detector on
[tylo.technology](https://tylo.technology). The site runs the same models, the
same calibration and the same thresholds, with sentence-level highlights and a
job queue on top.

License: Apache-2.0 (see [LICENSE](LICENSE)).

[![ci](https://github.com/TyloTechnology/ai-text-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/TyloTechnology/ai-text-detector/actions/workflows/ci.yml)

## Hosted demo

Try it without installing anything: [tylo.technology/detect](https://tylo.technology/detect)
(no account needed). For the full measured evaluation, see
[tylo.technology/guides/ai-detector-evaluation](https://tylo.technology/guides/ai-detector-evaluation).

## Quick start

```bash
# Python 3.12+ recommended; install the pinned CPU-reference versions
pip install -r requirements.txt

# Download the two models once (about 3.3 GB; verified against pinned checksums),
# then everything runs offline:
python scripts/fetch_models.py

python owenizer_detect.py --json /absolute/path/essay.txt
# Omit --json for the highlighted terminal report. --text and stdin also work.
```

Or install as a package:

```bash
pip install .          # console script: tylo-detect
tylo-detect --json essay.txt
```

## Key features

- **Calibrated ensemble** — Desklib + Vanguard classifier signals are
  averaged and mapped to a probability with balanced one-dimensional Platt
  scaling (`owenizer_detector/calibration.json`).
- **Document verdict + sentence highlights** — one `Human-written` /
  `AI-generated` / `Mixed` verdict, a document probability, and per-sentence
  probabilities for revision highlighting.
- **CPU by default** — no GPU required; opt-in CUDA placement exists and is
  not GPU-benchmarked.
- **Offline after the first download** — `HF_HUB_OFFLINE=1` works once the
  weights are fetched; no telemetry, no API keys.
- **Streaming scorer** — keep one process warm and score many texts without
  reloading models (`score_stream.py`).
- **Reproducible evaluation** — hash-pinned calibration, pinned model
  revisions, and published methodology ([docs/EVALUATION.md](docs/EVALUATION.md)).

## Measured evaluation results (October 2026)

These numbers come from a retrospective, document-level test on a held-out set
the detector never saw during calibration. Full tables with confidence
intervals and ROC data: [reports/BENCHMARKS.md](reports/BENCHMARKS.md).

| Measure | Result |
| --- | --- |
| Held-out documents | 149 (103 human, 46 AI) |
| AI documents flagged | 42 of 46 (91.3% true positives) |
| Human documents flagged | 0 of 103 (in this sample) |
| Held-out AUROC | 0.989 |
| Leave-one-source-out false positives | 3.35% of documents, pooled (18 of 538); 8.5% on the hardest held-out student source (17 of 200) |
| In-sample fit | document AUROC 0.994, window AUROC 0.962 |

A sample is not a population guarantee, and 0 of 103 does not mean the
false-positive rate is zero (the 95% confidence interval's upper bound is
3.6%). The leave-one-source-out number is the honest error range.
Sentence-level highlights are not evaluated separately. Short texts are
unreliable, and detectors make mistakes in both directions. A score is a
statistical estimate, never proof of authorship.

## Architecture

1. Each document is scored by two open classifiers at pinned revisions:
   - [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01)
     (`5fdea974…`, DeBERTa-v3-large, RAID-trained)
   - [ShantanuT01/vanguard-ai-text-detector](https://huggingface.co/ShantanuT01/vanguard-ai-text-detector)
     (`823061be…`, ModernBERT-large, PAN-CLEF 2026)
2. Their signals are averaged and mapped onto a calibrated probability with
   balanced one-dimensional Platt scaling, so a score of 80% means the fitted
   model assigns roughly 80% probability under this calibration. Treat
   calibrated scores as estimates over the labeled evaluation distribution,
   not as measured real-world probabilities.
3. Sentence windows are scored with the same pipeline for highlighting. The
   document score is the tested number; a sentence highlight only says that
   sentence crossed the threshold on its own, and short sentences hold
   little evidence.

The calibration corpus contained 348 planned window documents per classifier
(298 plain, 50 mixed). No rewrite drafts were added to the calibration data.

## CLI usage

```bash
python owenizer_detect.py essay.txt            # highlighted terminal report
python owenizer_detect.py --json essay.txt     # machine-readable JSON
python owenizer_detect.py --text "Exact prose" # inline text
cat essay.txt | python owenizer_detect.py      # stdin
python owenizer_detect.py --no-color essay.txt # plain output for logs
```

The JSON output carries the unrounded document probability, the verdict with
its confidence band, per-sentence probabilities and offsets, and the
component model signals. The terminal rounds probabilities to whole
percentages (99.6% displays as 100%).

## Python integration

```python
from owenizer_detector.pipeline import OwenizerDetector

result = OwenizerDetector().detect(text)
result.ai_probability   # calibrated document probability
result.verdict          # "Human-written" | "AI-generated" | "Mixed"
for sentence in result.sentences:
    sentence.text, sentence.ai_probability   # highlights
```

Keep one process alive for repeated scoring (models stay loaded) with the
streaming scorer:

```bash
python score_stream.py requests.jsonl > results.jsonl
# Each request: {"id":"draft-1","file":"/absolute/path/draft.txt"} or
# {"id":"draft-1","text":"Exact prose"}; omit the filename to read stdin.
```

Each request still gets the full document and sentence-window calculation;
there is no chat context or score history, and extra fields are rejected.
See [examples/](examples/) for runnable versions of all three interfaces.

## Reproducing the evaluation

The evaluation scripts, the hash-split rule, the leave-one-source-out
procedure, and the per-source accounting are documented in
[docs/EVALUATION.md](docs/EVALUATION.md). In short:

- `scripts/build_eval.py` (seeded) assembles the corpus;
- `scripts/extract.py` → `scripts/verify_calibration_run.py` →
  `scripts/complete_calibration.py` produce and verify a calibration run;
- `reports/calibration-report.json` pins input/feature SHA-256 hashes, so a
  reproduction with the same corpora is checkable bit-for-bit.

The evaluation data itself (including student writing) is not redistributed;
see [DATA_LICENSES.md](DATA_LICENSES.md).

## Resource requirements

- **Memory:** about 4 GB RAM in the tested configuration (reported
  operationally; not re-measured in this repository).
- **Disk:** about 3.3 GB for the two model weights, fetched once by
  `scripts/fetch_models.py`.
- **Compute:** CPU by default; set `OWENIZER_DETECTOR_THREADS` to control
  parallelism. Optional CUDA (`OWENIZER_DETECTOR_DEVICE=cuda`) is supported
  for the classifier ensemble but has not been GPU-benchmarked.

## Privacy and responsible use

Scoring is local and offline-first. With `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` no network request is made while scoring, and the
repository contains no telemetry. See [SECURITY.md](SECURITY.md).

Classifications are statistical estimates, not proof of authorship. Do not
use them as the sole basis for academic penalties, employment decisions, or
other high-stakes judgments. Unsupported inputs include very short texts,
heavily obfuscated or cross-domain text, and languages outside the training
distribution.

## Limitations

- Document-level performance does not establish sentence-level accuracy;
  the highlights were not separately evaluated.
- False positives and false negatives occur; per-source rates vary (0%–8.5%
  on the human side in leave-one-source-out testing).
- A Markdown heading directly adjoining prose without a blank line can merge
  prose into the heading for sentence highlighting (document classification
  still receives the full text).
- Calibrated probabilities are fit diagnostics for the labeled evaluation
  distribution, not verified real-world probabilities.
- The pipeline intentionally contains no detector-evasion guidance; it is a
  measurement tool, not a bypass tool.

## Contributing and licensing

- [CONTRIBUTING.md](CONTRIBUTING.md) — setup, test workflow, honest-claims rules.
- [CHANGELOG.md](CHANGELOG.md) · [SECURITY.md](SECURITY.md) ·
  [MODEL_CARD.md](MODEL_CARD.md) · [CITATION.cff](CITATION.cff)
- Code: Apache-2.0, Copyright 2026 Tylo — [LICENSE](LICENSE).
- Model weights are downloaded at install time and carry their own licenses:
  see [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and
  [DATA_LICENSES.md](DATA_LICENSES.md).

## Powered by

Tylo is an AI detector and AI humanizer for people who want their writing to
sound like them. Check a draft for free at
[tylo.technology/detect](https://tylo.technology/detect).
