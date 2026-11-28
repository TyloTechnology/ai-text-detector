"""Assemble the labeled evaluation set at data/eval.jsonl.

Human: pre-ChatGPT Wikipedia, non-Anglophone PMC papers and a little public-domain literature
(TextSight 2026), PERSUADE 2.0 student essays (grades 6-12, 2010-2020) and Beemo human answers.
AI: TextSight's five 2026 models, Beemo's open-model outputs and their GPT-4o rewrites, and
Claude Opus 5.5 essays written for this project (data/raw/claude_essays_*.txt).
"""
import glob
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
rng = random.Random(7)


def words(t: str) -> int:
    return len(t.split())


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


rows = []


def add(id_, label, source, text, genre):
    text = text.strip()
    if words(text) >= 60:
        rows.append({"id": id_, "label": label, "source": source, "genre": genre, "text": text})


ts = RAW / "textsight" / "data"
for r in jsonl(ts / "human_wikipedia_pre2022.jsonl"):
    add(r["id"], 0, "wikipedia_pre2022", r["text"], "encyclopedic")
for r in jsonl(ts / "human_pmc_ccby_nonanglophone.jsonl"):
    add(r["id"], 0, "pmc_nonanglophone", r["text"], "academic")
lit = jsonl(ts / "human_literature_publicdomain.jsonl")
for r in rng.sample(lit, 40):
    add(r["id"], 0, "literature_pre1940", r["text"], "literature")
for r in jsonl(ts / "ai_generated_2026-09-29.jsonl"):
    add(r["id"], 1, r["source"], r["text"], r.get("genre", "encyclopedic"))

persuade = pd.read_csv(RAW / "persuade" / "persuade_full_text.csv")
persuade = persuade[persuade.full_text.str.split().str.len().between(150, 900)]
for _, r in persuade.sample(200, random_state=7).iterrows():
    add("persuade-" + r.essay_id_comp, 0, "persuade_student", r.full_text, "student_essay")

beemo = pd.read_parquet(RAW / "beemo" / "data" / "train-00000-of-00001.parquet")
beemo = beemo[(beemo.model_output.str.split().str.len() >= 100) & (beemo.human_output.str.split().str.len() >= 100)]
picked = beemo.sample(100, random_state=7)
for i, (_, r) in enumerate(picked.iterrows()):
    add(f"beemo-h-{r.id}", 0, "beemo_human", r.human_output, r.category)
    add(f"beemo-m-{r.id}", 1, "beemo_" + r.model.split("/")[-1], r.model_output, r.category)
    if i < 60 and isinstance(r["gpt-4o_edits"], str):
        add(f"beemo-g-{r.id}", 1, "beemo_gpt4o_rewrite", r["gpt-4o_edits"], r.category)

for path in sorted(glob.glob(str(RAW / "claude_essays_*.txt"))):
    for block in re.split(r"^### ", Path(path).read_text(), flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        cid, genre, _prompt = [x.strip() for x in header.split("|", 2)]
        add("claude-" + cid, 1, "claude-opus-5.5", body, genre)

out = ROOT / "data" / "eval.jsonl"
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} rows to {out}")
print(pd.DataFrame(rows).groupby(["label", "source"]).size().to_string())
