# Examples

Everything here needs the two model weights once (about 3.3 GB total):

```bash
python scripts/fetch_models.py
```

After that, all examples run offline (`HF_HUB_OFFLINE=1`). Results are
statistical estimates, not proof of authorship.

| File | What it shows |
|---|---|
| `cli-json.sh` | Fetch models, then score `sample-essay.txt` as JSON via the CLI |
| `python-api.py` | The Python API: `OwenizerDetector().detect(text)` |
| `stream-demo.py` | Driving the long-lived `score_stream.py` process from Python |
| `requests.jsonl` | Request file for `python score_stream.py examples/requests.jsonl` (run from the repo root; `file` paths resolve from the current directory) |

`sample-essay.txt` is original sample text written for this repository.
