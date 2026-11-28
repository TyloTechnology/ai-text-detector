# Tylo AI text detector

An open-source AI-text detector: a calibrated ensemble of two Hugging Face models
(Desklib and Vanguard) with a CLI and a streaming scorer. It runs on CPU with about 4 GB of
RAM, needs no API key, and your text never leaves the machine.

This is the scoring core that powers the free detector on [tylo.technology](https://tylo.technology).
The site runs the same models, the same calibration and the same thresholds, with sentence-level
highlights and a job queue on top.

License: Apache-2.0 (see [LICENSE](LICENSE)).

## Results (October 2026 evaluation)

These numbers come from a retrospective, document-level test on a held-out set the detector
never saw during calibration:

| Measure | Result |
| --- | --- |
| Held-out documents | 149 (103 human, 46 AI) |
| AI documents flagged | 42 of 46 (91.3% true positives) |
| Human documents flagged | 0 of 103 (in this sample) |
| Held-out AUROC | 0.989 |
| Leave-one-source-out false positives | 3.35% of documents, pooled (8.5% on the hardest held-out student source: 17 of 200 documents; 18 of 538 human documents overall) |
| In-sample fit | document AUROC 0.994, window AUROC 0.962 |

A sample is not a population guarantee, and 0 of 103 does not mean the false-positive rate is
zero. The leave-one-source-out number is the honest error range. Sentence-level highlights are
not evaluated separately. Short texts are unreliable, and detectors make mistakes in both
directions. A score is a statistical estimate, never proof of authorship.

## How it works

1. Each document is scored by two open classifiers:
   - [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01)
   - [ShantanuT01/vanguard-ai-text-detector](https://huggingface.co/ShantanuT01/vanguard-ai-text-detector)
2. Their signals are averaged and mapped onto a calibrated probability with balanced
   one-dimensional Platt scaling (`owenizer_detector/calibration.json`), so a score of 80%
   means about eight in ten documents like it are AI.
3. Sentence windows are scored with the same pipeline for highlighting. The document score is
   the tested number; a sentence highlight only says that sentence crossed the threshold on its
   own, and short sentences hold little evidence.

The calibration corpus contained 348 planned window documents per classifier (298 plain, 50
mixed). No rewrite drafts were added to the calibration data.

## Quick start

```bash
# Python 3.12+ recommended; install the pinned CPU versions
pip install -r requirements.txt

# Download the two models once (then everything runs offline)
python owenizer_detect.py --json /absolute/path/essay.txt
# Omit --json for the highlighted terminal report. --text and stdin also work.
```

Repeated scoring without reloading models (about 4 GB resident, loads once):

```bash
python score_stream.py requests.jsonl > results.jsonl
# Each request: {"id":"draft-1","file":"/absolute/path/draft.txt"} or {"id":"draft-1","text":"Exact prose"}
```

Optional CUDA: set `OWENIZER_DETECTOR_DEVICE=cuda` (or `cuda:N`). Run
`.venv/bin/python -B runtime_check.py --device cuda` on the target machine first. CPU stays the
default.

## Validation

- `reports/calibration-report.json` holds the held-out and leave-one-source-out numbers above.
- `scripts/complete_calibration.py RUN --publish` verifies extraction provenance, fits and
  publishes a calibration run atomically.
- A 30-text control run (18 human, 12 generated) showed no constant output: 17 of 18 human
  controls were labelled human and none AI; 9 of 12 generated controls were labelled AI.
- The tests in `tests/` cover calibration, CLI input, device placement, batching and the
  streaming scorer. Run them with `python -m unittest discover tests`.

The detector is a statistical tool. It does not prove authorship, and it does not claim to make
text undetectable. Read the method and the limits before you rely on a score.

## What is not in this repository

- The evaluation datasets (they include student writing and stay private).
- The calibration extraction caches and raw feature dumps.
- The website's queue, highlights UI and deletion policy, which live in the Tylo codebase.

## Powered by

Tylo is an AI detector and AI humanizer for people who want their writing to sound like them.
Check a draft for free at [tylo.technology/detect](https://tylo.technology/detect), and read the
full evaluation at [tylo.technology/guides/ai-detector-evaluation](https://tylo.technology/guides/ai-detector-evaluation).
