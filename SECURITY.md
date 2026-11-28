# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x (current) | Yes |

## What this project does and does not do with your text

- Scoring is **local and offline-first**: with `HF_HUB_OFFLINE=1` (and
  `TRANSFORMERS_OFFLINE=1`) no network request is made while scoring. Text goes
  into the model on the machine you run it on and is not transmitted anywhere.
- **No telemetry.** The repository contains no analytics, phone-home, or
  usage-reporting code. The only network operation in the codebase is the
  model download itself (`scripts/fetch_models.py`).
- **No model weights are committed.** Weights are downloaded at install time
  from the Hugging Face Hub at pinned revisions and checksum-verified.
- **No evaluation data is committed.** The `data/` directory (which includes
  student writing) is gitignored by policy and must never be committed or
  force-added. Only aggregate metrics and provenance hashes ship in
  `reports/` and `owenizer_detector/calibration.json`.
- The streaming scorer emits only error *types* on model failures
  (`score_stream.py`), never model exception text, so input text cannot leak
  through error messages.

## Reporting a vulnerability

Report privately via GitHub Security Advisories
(https://github.com/TyloTechnology/ai-text-detector/security/advisories/new)
or, if that is not available, open a regular issue. Include:

- affected version(s),
- a minimal reproduction (without private or confidential text),
- expected vs observed behavior.

Best effort: we aim to acknowledge within a few days and fix confirmed
security issues promptly. There is no bug bounty program and no SLA.

## Out of scope

- Detection accuracy issues (use a regular issue).
- Supply-chain risks in the pinned PyPI/Hugging Face dependencies (tracked
  upstream; please report, but fixes may require upstream releases).
- Misuse of a statistical classifier as proof of authorship — this tool is
  explicitly not for high-stakes decisions; see the model card.
