"""Build data/mixed.jsonl: documents that splice human and AI paragraphs, with the AI character spans
recorded, to test whether sentence highlighting finds the AI part.

Pairs are genre-matched: PERSUADE student essays with Claude essays, and pre-2022 Wikipedia with
TextSight's 2026 encyclopedic AI passages.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rng = random.Random(11)
rows = [json.loads(l) for l in open(ROOT / "data" / "eval.jsonl")]
by = lambda pred: [r for r in rows if pred(r)]

pairs = []
students = by(lambda r: r["source"] == "persuade_student")
claude = by(lambda r: r["source"] == "claude-opus-5.5")
wiki = by(lambda r: r["source"] == "wikipedia_pre2022")
ts_ai = by(lambda r: r["id"].startswith("ai2026") and r.get("genre") == "encyclopedic")
for i in range(30):
    pairs.append((rng.choice(students), claude[i % len(claude)]))
for i in range(min(20, len(ts_ai))):
    pairs.append((rng.choice(wiki), ts_ai[i]))


def paragraphs(text):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) == 1:  # split a single block roughly in half at a sentence boundary
        t = paras[0]
        cut = t.find(". ", len(t) // 2)
        paras = [t[: cut + 1], t[cut + 2 :]] if cut > 0 else paras
    return paras


out = []
for n, (human, ai) in enumerate(pairs):
    h, a = paragraphs(human["text"]), paragraphs(ai["text"])
    layout = ["human_then_ai", "ai_then_human", "ai_in_middle"][n % 3]
    if layout == "human_then_ai":
        parts = [(p, 0) for p in h[: max(1, len(h) // 2)]] + [(p, 1) for p in a[len(a) // 2 :]]
    elif layout == "ai_then_human":
        parts = [(p, 1) for p in a[: max(1, len(a) // 2)]] + [(p, 0) for p in h[len(h) // 2 :]]
    else:
        k = max(1, len(h) // 3)
        parts = [(p, 0) for p in h[:k]] + [(p, 1) for p in a[1:2] or a[:1]] + [(p, 0) for p in h[k : 2 * k]]
    text, spans, pos = "", [], 0
    for p, is_ai in parts:
        if text:
            text += "\n\n"
        start = len(text)
        text += p
        if is_ai:
            spans.append([start, len(text)])
    out.append({"id": f"mixed-{n}", "label": 1, "source": "mixed_" + layout, "genre": human["genre"],
                "text": text, "ai_spans": spans, "parts": [human["id"], ai["id"]]})

with open(ROOT / "data" / "mixed.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(out)} mixed documents")
