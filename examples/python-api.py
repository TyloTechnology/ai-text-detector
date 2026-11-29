#!/usr/bin/env python3
"""Minimal Python API example for the calibrated detector.

First run: python scripts/fetch_models.py  (downloads ~3.3 GB once).
After that, set HF_HUB_OFFLINE=1 to run fully offline.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tylo_detector.pipeline import TyloDetector  # noqa: E402

text = Path(__file__).with_name("sample-essay.txt").read_text(encoding="utf-8")
result = TyloDetector().detect(text)
print(json.dumps(result.to_dict(), indent=2))
