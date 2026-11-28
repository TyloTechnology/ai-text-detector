#!/usr/bin/env python3
"""Score successive JSON lines with one loaded detector and no conversation history.

Input: {"id":"optional label","text":"exact prose"} or {"file":"essay.txt"}.
Output: {"id":...,"scoring_mode":"full","result":<original detector result>}.
Only model weights/tokenizers are reused. Every text gets the original full
document/window calculation; previous requests, timestamps and scores are not
inputs. Run in a single process to avoid repeated model loading.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("OWENIZER_DETECTOR_THREADS", "4")


def request_text(request):
    if not isinstance(request, dict) or set(request) - {"id", "text", "file"}:
        raise ValueError("Only id and exactly one of text/file are accepted; no history or time inputs.")
    if ("text" in request) == ("file" in request):
        raise ValueError("Provide exactly one text or file input.")
    identifier = request.get("id")
    if identifier is not None and not isinstance(identifier, (str, int)):
        raise ValueError("id must be a string or integer label.")
    if "text" in request:
        text = request["text"]
    else:
        location = request["file"]
        if not isinstance(location, str) or not location:
            raise ValueError("file must be a nonempty path.")
        text = Path(location).read_bytes().decode("utf-8")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be a nonempty string.")
    return text


def serve(lines, output, detector_factory=None):
    """No request ledger or chat state; detect() receives only the current text."""
    detector = None
    for line in lines:
        if not line.strip():
            continue
        request = None
        try:
            request = json.loads(line)
            text = request_text(request)
        except (ValueError, UnicodeError, OSError) as error:
            response = {"id": request.get("id") if isinstance(request, dict) else None,
                        "error": str(error) if type(error) is ValueError else type(error).__name__}
            output.write(json.dumps(response, allow_nan=False) + "\n")
            output.flush()
            continue
        try:
            if detector is None:
                if detector_factory is None:
                    from owenizer_detector.pipeline import OwenizerDetector
                    detector_factory = OwenizerDetector
                detector = detector_factory(keep_loaded=True)
            result = detector.detect(text).to_dict()
            json.dumps(result, allow_nan=False)
            response = {"id": request.get("id"), "scoring_mode": "full", "result": result}
        except Exception as error:
            # Model exceptions may contain input text. Emit only their type.
            response = {"id": request.get("id") if isinstance(request, dict) else None,
                        "error": type(error).__name__}
            # A failed model operation cannot leave a possibly damaged model live.
            detector = None
        output.write(json.dumps(response, allow_nan=False) + "\n")
        output.flush()
    return detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", nargs="?", type=Path, help="JSONL file, or stdin until EOF")
    args = parser.parse_args()
    if args.requests:
        with args.requests.open(encoding="utf-8") as stream:
            serve(stream, sys.stdout)
    else:
        serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
