# Contributing

Thanks for helping make a transparent, reproducible AI-text detector. The
project is small and deliberately boring: pinned dependencies, hash-pinned
calibration, and no unpublished numbers.

## Development setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # pinned CPU-reference versions
.venv/bin/pip install ".[eval]"                # pandas/scikit-learn for scripts/evaluate.py etc.
.venv/bin/python scripts/fetch_models.py       # one-time, ~3.3 GB
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m unittest discover tests -v
```

The test suite is unit-level and runs fully offline (CI enforces
`HF_HUB_OFFLINE=1`). The weight-identity tests skip themselves when the
private owenize evaluation helper is not present, so a standalone clone
passes without any sibling repository.

## Style

- Dense, minimal-whitespace code. Match the surrounding file instead of
  reformatting. No formatter is configured; do not add bulk reformats.
- Keep the CLI and `score_stream.py` file-based workflows intact: the Tylo
  website worker invokes `score_stream.py` by path.
- No logging of scored text. The streaming scorer must keep emitting only
  error types, never exception text.

## Honest-claims rules (non-negotiable)

- Every published number must come from `reports/calibration-report.json` or
  the files in `reports/` that transcribe it. No invented benchmarks.
- Document-level performance does not establish sentence-level accuracy.
- Scores are statistical estimates, not proof of authorship. Never claim a
  tool can make text "undetectable" or guarantee a detector score.
- Per-source accounting must keep the distinction that matters:
  18/538 = 3.35% is the pooled leave-one-source-out false-positive rate;
  17/200 = 8.5% is the hardest single held-out source
  (`persuade_student`). See `docs/EVALUATION.md`.

## Calibration and model changes

- Model weights are pinned to revisions in `owenizer_detector/models.py` and
  checksum-verified by `scripts/fetch_models.py`. A change to any pin, or to
  the pipeline code, changes the detector's identity: it must be validated
  and adopted explicitly (re-run the evaluation, record the new hashes and
  fingerprint in the calibration metadata), never silently.
- Calibration runs are produced by
  `scripts/extract.py` → `scripts/verify_calibration_run.py` →
  `scripts/complete_calibration.py`; see `docs/EVALUATION.md` for the full
  procedure and the required `data/` inputs (not in this repository).

## Commit messages

Plain imperative subject lines ("Pin classifier revisions to ..."), body
lines explaining why. Commits are attributed to the project identity; do not
rebase or amend published history.

## License

All contributions are under the Apache License 2.0 (see `LICENSE`). By
submitting a pull request you agree to license your contribution under it.
Third-party model weights carry their own licenses — see `NOTICE`,
`THIRD_PARTY_NOTICES.md`, and `MODEL_CARD.md`.
