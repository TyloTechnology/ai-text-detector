#!/usr/bin/env python3
"""Owenizer detector: estimate how likely a text is AI-generated and show which sentences read as AI.

  ./owenizer_detect.py essay.txt
  pbpaste | ./owenizer_detect.py
  ./owenizer_detect.py --json essay.txt
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from owenizer_detector.pipeline import OwenizerDetector  # noqa: E402

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
HIGH, MED, LOW = "\033[48;5;217m\033[30m", "\033[48;5;229m\033[30m", ""


def band(p):
    if p is None:
        return "unscored"
    return "ai" if p >= 0.8 else "maybe" if p >= 0.5 else "human"


def render(text, result, color=True):
    c = (lambda code: code) if color else (lambda code: "")
    p = result.ai_probability
    lines = []
    lines.append(f"{c(BOLD)}Owenizer detector{c(RESET)}")
    lines.append(f"{c(BOLD)}AI probability: {p:.0%}{c(RESET)}   verdict: {c(BOLD)}{result.verdict}{c(RESET)} ({result.confidence} confidence)")
    lines.append(f"Sentences that read as AI: {result.ai_share:.0%} of {result.words} words")
    for w in result.warnings:
        lines.append(f"{c(DIM)}note: {w}{c(RESET)}")
    lines.append("")

    # The text itself, with flagged sentences highlighted in place.
    out, pos = [], 0
    for s in result.sentences:
        out.append(text[pos : s.start])
        b = band(s.ai_probability)
        style = HIGH if b == "ai" else MED if b == "maybe" else LOW
        out.append(f"{c(style)}{text[s.start:s.end]}{c(RESET) if style else ''}")
        pos = s.end
    out.append(text[pos:])
    lines.append("".join(out).strip())
    lines.append("")
    if color:
        lines.append(f"{HIGH} likely AI (80%+) {RESET}  {MED} possibly AI (50-80%) {RESET}  unhighlighted: reads as human")
    else:
        flagged = [s for s in result.sentences if band(s.ai_probability) in ("ai", "maybe")]
        lines.append("Flagged sentences:")
        for s in flagged:
            lines.append(f"  [{s.ai_probability:.0%}] {s.text}")
        if not flagged:
            lines.append("  (none)")

    sig = result.signals
    lines.append("")
    lines.append(f"{c(DIM)}signals:")
    lines.append("  model probabilities: " + ", ".join(f"{k} {v:.0%}" for k, v in sig["components"].items()))
    if sig.get("binoculars") is not None:
        lines.append(f"  binoculars score: {sig['binoculars']:.3f} (lower is more AI-like; about 0.9 and below is typical of AI)")
        lines.append(f"  perplexity: {sig['perplexity']:.1f} (how surprising the wording is to a small language model)")
    lines.append(f"  sentence length variation: {sig['sentence_length_variation']:.2f} (human writing usually varies more)")
    if sig["llm_phrases"]:
        lines.append("  common LLM phrasing: " + ", ".join(sig["llm_phrases"][:12]))
    lines.append(f"This is a statistical estimate, not proof of who wrote the text.{c(RESET)}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="text file to check (default: read stdin)")
    ap.add_argument("--text", help="check this string instead of a file")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args(argv)

    if args.text is not None:
        text = args.text
    elif args.file:
        text = Path(args.file).read_bytes().decode("utf-8")
    else:
        text = sys.stdin.buffer.read().decode("utf-8")
    if not text.strip():
        ap.error("no text given")

    result = OwenizerDetector().detect(text)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(render(text, result, color=not args.no_color and sys.stdout.isatty()))


if __name__ == "__main__":
    main()
