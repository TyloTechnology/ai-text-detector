"""Score data/eval.jsonl with one component and cache the results (resumable).

  python scripts/extract.py vanguard            # document-level logits
  python scripts/extract.py vanguard --windows  # also per-window logits for sentence highlighting
  python scripts/extract.py binoculars --windows
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from owenizer_detector.models import CLASSIFIERS, Binoculars, Classifier, span_features  # noqa: E402
from owenizer_detector.text import is_prose, split_sentences, windows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("component")
ap.add_argument("--windows", action="store_true")
ap.add_argument("--limit", type=int)
ap.add_argument("--ids", help="file of ids to restrict to")
ap.add_argument("--data", default=str(ROOT / "data" / "eval.jsonl"))
ap.add_argument("--output", type=Path, help="isolated resumable feature cache (default: data/features/component[_windows].jsonl)")
ap.add_argument("--batch-tokens", type=int, default=4096, help="inference batch budget; model and scoring formula are unchanged")
args = ap.parse_args()
if args.batch_tokens < 128:
    ap.error("--batch-tokens must be at least 128")

rows = [json.loads(l) for l in open(args.data)]
if args.ids:
    keep = set(Path(args.ids).read_text().split())
    rows = [r for r in rows if r["id"] in keep]
rows = rows[: args.limit] if args.limit else rows
out_path = args.output if args.output else ROOT / "data" / "features" / f"{args.component}{'_windows' if args.windows else ''}.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)
done = set()
if out_path.exists():
    done = {json.loads(l)["id"] for l in open(out_path)}
rows = [r for r in rows if r["id"] not in done]
print(f"{args.component}: {len(rows)} to score, {len(done)} cached", flush=True)
if not rows:
    raise SystemExit(0)

if args.component == "binoculars":
    model = Binoculars()
else:
    assert args.component in CLASSIFIERS, args.component
    model = Classifier(args.component)


def prose_windows(text):
    sents = [s for s in split_sentences(text) if is_prose(s)]
    return sents, windows(sents)


t0 = time.time()
with open(out_path, "a") as f:
    for n, r in enumerate(rows, 1):
        rec = {"id": r["id"]}
        if args.component == "binoculars":
            stats = model.token_stats(r["text"])
            rec["doc"] = span_features(stats, 0, len(r["text"]))
            if args.windows:
                sents, wins = prose_windows(r["text"])
                rec["windows"] = [[i, j, span_features(stats, sents[i].start, sents[j - 1].end)] for i, j in wins]
        else:
            if args.windows:
                sents, wins = prose_windows(r["text"])
                texts = [r["text"]] + [" ".join(s.text for s in sents[i:j]) for i, j in wins]
                logits = model.logits(texts, batch_tokens=args.batch_tokens)
                rec["doc"] = logits[0]
                rec["windows"] = [[i, j, lg] for (i, j), lg in zip(wins, logits[1:])]
            else:
                rec["doc"] = model.logits([r["text"]], batch_tokens=args.batch_tokens)[0]
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if n % 25 == 0 or n == len(rows):
            el = time.time() - t0
            print(f"  {n}/{len(rows)}  {el / n:.2f}s/doc  eta {el / n * (len(rows) - n) / 60:.1f} min", flush=True)
