# Changelog

Notable changes to the project are recorded here. The format is
human-readable; version numbers follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-28

Initial public release.

### Added

- Calibrated ensemble detector: Desklib + Vanguard classifiers with balanced
  one-dimensional Platt scaling (`owenizer_detector/`).
- CLI (`owenizer_detect.py`, `tylo-detect` entry point) and streaming scorer
  (`score_stream.py`) for repeated scoring without model reloads.
- Pinned model revisions with LFS checksum verification
  (`scripts/fetch_models.py`).
- Evaluation and calibration tooling (`scripts/`) and the calibration report
  (`reports/calibration-report.json`).
- Public documentation: `MODEL_CARD.md`, `NOTICE`, `THIRD_PARTY_NOTICES.md`,
  `DATA_LICENSES.md`, `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`,
  `docs/EVALUATION.md`, benchmark presentation (`reports/`), and runnable
  examples (`examples/`).
- CI: offline unit-test matrix plus package build (`.github/workflows/ci.yml`).
- Packaging: `pyproject.toml` (distribution `tylo-detector`, console script
  `tylo-detect`, `[eval]` extra for evaluation scripts).

### Changed

- License: the repository was initially prepared under MIT and switched to
  Apache-2.0 before the first public release, with attribution notices for
  the upstream model weights.

### Notes

- Evaluation data (`data/`, including student writing) is intentionally not
  redistributed; aggregate metrics and provenance hashes are published
  instead. See `docs/EVALUATION.md` and `DATA_LICENSES.md`.
