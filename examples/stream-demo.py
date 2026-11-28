#!/usr/bin/env python3
"""Drive the streaming scorer (score_stream.py) from Python.

The scorer keeps the models loaded between requests; every request still gets
the full document + sentence-window calculation. First run needs the models:

    python scripts/fetch_models.py
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sample = Path(__file__).with_name("sample-essay.txt").read_text(encoding="utf-8")
requests = [
    {"id": "sample-1", "text": sample},
    {"id": "sample-2", "text": "The results of this study suggest that further research is needed."},
]

process = subprocess.Popen(
    [sys.executable, "score_stream.py"],
    cwd=REPO,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
for request in requests:
    process.stdin.write(json.dumps(request) + "\n")
process.stdin.close()
for line in process.stdout:
    response = json.loads(line)
    if "error" in response:
        print(response["id"], "error:", response["error"])
    else:
        print(response["id"], response["result"]["verdict"])
process.wait()
