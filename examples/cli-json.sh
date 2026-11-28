#!/usr/bin/env bash
# CLI demo: fetch the pinned models once, then score a file as JSON.
# First run downloads about 3.3 GB; after that everything works offline.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${HF_HUB_OFFLINE:-}" != "1" ]]; then
  python scripts/fetch_models.py
fi
python owenizer_detect.py --json examples/sample-essay.txt
