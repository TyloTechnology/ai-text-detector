"""Fit the Owenizer detector's calibration (owenizer_detector/calibration.json) and report accuracy.

Document score: the average of the Desklib and Vanguard logits, each standardized against
pre-ChatGPT human writing, mapped to a probability with Platt scaling. Leave-one-source-out
validation motivated this unweighted average. Platt scaling and verdict thresholds are still
fitted parameters. Metrics printed by this script describe the calibration set, not a held-out
accuracy or false-positive guarantee.

Sentence scores use the same recipe on overlapping sentence windows, standardized against human
windows. Spliced human/AI documents (data/mixed.jsonl) test whether the highlights land on the AI part.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from owenizer_detector.text import is_prose, split_sentences, windows  # noqa: E402

COMPONENTS = ["desklib", "vanguard"]
CLEAN_HUMAN = ["persuade_student", "pmc_nonanglophone", "wikipedia_pre2022"]
FEATS = ROOT / "data" / "features"


def jl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def feature_rows(path):
    """Reject ambiguous or nonfinite cached features before fitting any parameters."""
    rows = {}
    for row in jl(path):
        if row["id"] in rows:
            raise ValueError(f"Duplicate feature ID in {path.name}: {row['id']}")
        if type(row.get("doc")) not in (int, float) or not math.isfinite(row["doc"]):
            raise ValueError(f"Invalid document logit in {path.name}: {row['id']}")
        rows[row["id"]] = row
    return rows


def validate_windows(components, texts, required):
    for name, records in components.items():
        missing = required - records.keys()
        if missing:
            raise ValueError(f"{name}: {len(missing)} required window documents are missing")
        for id_, row in records.items():
            if id_ not in texts:
                raise ValueError(f"{name}: unknown window document {id_}")
            prose = [s for s in split_sentences(texts[id_]["text"]) if is_prose(s)]
            expected = windows(prose)
            actual = row.get("windows", [])
            if [tuple(span[:2]) for span in actual] != expected:
                raise ValueError(f"{name}: missing, reordered or misaligned windows for {id_}")
            if any(len(span) != 3 or type(span[2]) not in (int, float) or not math.isfinite(span[2]) for span in actual):
                raise ValueError(f"{name}: invalid window logit for {id_}")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".calibration-", delete=False) as f:
            temporary = Path(f.name)
            f.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def platt(s, y):
    lr = LogisticRegression(class_weight="balanced").fit(np.asarray(s).reshape(-1, 1), y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def linear_model(mu, sd, a, b):
    return {"features": COMPONENTS, "mean": list(mu), "scale": list(sd),
            "coef": [a / len(COMPONENTS)] * len(COMPONENTS), "intercept": b}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=FEATS, help="complete feature directory; permits an isolated calibration run")
    ap.add_argument("--output", type=Path, default=ROOT / "owenizer_detector/calibration.json")
    args = ap.parse_args(argv)
    eval_rows = {r["id"]: r for r in jl(ROOT / "data" / "eval.jsonl")}
    mixed = {r["id"]: r for r in jl(ROOT / "data" / "mixed.jsonl")}
    selected = set((ROOT / "data/window_ids.txt").read_text().split())
    if not selected <= eval_rows.keys() | mixed.keys():
        raise ValueError("The planned window sample contains unknown evaluation IDs")
    df = pd.DataFrame(eval_rows.values()).set_index("id")
    for c in COMPONENTS:
        records = feature_rows(args.features / f"{c}.jsonl")
        if not eval_rows.keys() <= records.keys():
            raise ValueError(f"{c}: document-level features are incomplete")
        df[c] = pd.Series({id_: r["doc"] for id_, r in records.items()})
    win = {c: feature_rows(args.features / f"{c}_windows.jsonl") for c in COMPONENTS}
    validate_windows(win, {**eval_rows, **mixed}, selected | mixed.keys())
    df = df[~df.source.isin(["literature_pre1940", "beemo_human"])]
    human = df[df.source.isin(CLEAN_HUMAN)]

    # ---- document level ----
    mu, sd = human[COMPONENTS].mean().values, human[COMPONENTS].std().values
    df["s"] = ((df[COMPONENTS].values - mu) / sd).mean(1)
    a, b = platt(df.s, df.label)
    df["p"] = sigmoid(a * df.s + b)
    # "AI" verdict: no clean human group is flagged more than 1% of the time.
    t_ai = max(np.quantile(df[df.source == g].p, 0.99) for g in CLEAN_HUMAN)
    # "Human" verdict: at most 5% of AI documents score below it.
    t_human = min(float(np.quantile(df[df.label == 1].p, 0.05)), t_ai)

    print(f"document calibration fit (in-sample): {len(df)} docs, AUROC {roc_auc_score(df.label, df.p):.3f}")
    print(f"  AI threshold p>={t_ai:.3f}  human threshold p<{t_human:.3f}")
    verdict = np.where(df.p >= t_ai, "AI", np.where(df.p < t_human, "Human", "Mixed/unsure"))
    tab = pd.crosstab(df.source, verdict, normalize="index").round(2)
    tab.insert(0, "n", df.groupby("source").size())
    print(tab.to_string())

    # ---- sentence level (windows) ----
    ids = set.intersection(*(set(w) for w in win.values()))
    recs = []
    for i in sorted(ids):
        a_rows, b_rows = win["desklib"][i]["windows"], win["vanguard"][i]["windows"]
        for (s0, e0, d), (_, _, v) in zip(a_rows, b_rows):
            recs.append({"id": i, "start": s0, "end": e0, "desklib": d, "vanguard": v})
    w = pd.DataFrame(recs)
    plain = w[~w.id.str.startswith("mixed-")].copy()
    plain["label"] = plain.id.map(lambda i: eval_rows[i]["label"])
    plain["source"] = plain.id.map(lambda i: eval_rows[i]["source"])
    plain = plain[~plain.source.isin(["literature_pre1940", "beemo_human"])]
    wh = plain[plain.source.isin(CLEAN_HUMAN)]
    wmu, wsd = wh[COMPONENTS].mean().values, wh[COMPONENTS].std().values
    plain["s"] = ((plain[COMPONENTS].values - wmu) / wsd).mean(1)
    wa, wb = platt(plain.s, plain.label)
    print(f"\nwindow calibration fit (in-sample): {len(plain)} windows from {plain.id.nunique()} docs, "
          f"AUROC {roc_auc_score(plain.label, plain.s):.3f}")
    print("  share of windows scored >= 0.5, by source:")
    plain["p"] = sigmoid(wa * plain.s + wb)
    print((plain.groupby("source").p.apply(lambda p: (p >= 0.5).mean())).round(2).to_string())

    # Spliced documents: does each sentence's score match whether it came from the AI part?
    ys, ps, doc_hits = [], [], []
    for mid, r in mixed.items():
        if mid not in ids:
            continue
        sents = [s for s in split_sentences(r["text"]) if is_prose(s)]
        sums, cnt = np.zeros(len(sents)), np.zeros(len(sents))
        for (i, j, d), (_, _, v) in zip(win["desklib"][mid]["windows"], win["vanguard"][mid]["windows"]):
            z = wa * (((d - wmu[0]) / wsd[0] + (v - wmu[1]) / wsd[1]) / 2) + wb
            sums[i:j] += z
            cnt[i:j] += 1
        sp = sigmoid(sums / np.maximum(cnt, 1))
        sy = np.array([any(a0 <= s.start < a1 for a0, a1 in r["ai_spans"]) for s in sents], dtype=int)
        ys.extend(sy)
        ps.extend(sp)
        if sy.any() and (1 - sy).any():
            doc_hits.append(roc_auc_score(sy, sp))
    ys, ps = np.array(ys), np.array(ps)
    if len(ys):
        print(f"\nspliced-document diagnostic (source texts overlap calibration): {len(doc_hits)} docs, {len(ys)} sentences")
        print(f"  sentence AUROC (pooled) {roc_auc_score(ys, ps):.3f}, median per-document AUROC {np.median(doc_hits):.3f}")
        print(f"  AI sentences highlighted (p>=0.5): {(ps[ys == 1] >= 0.5).mean():.0%}, "
              f"human sentences highlighted: {(ps[ys == 0] >= 0.5).mean():.0%}")

    cal = {
        "classifiers": COMPONENTS,
        "binoculars": False,
        "doc": linear_model(mu, sd, a, b),
        "window": linear_model(wmu, wsd, wa, wb),
        "thresholds": {"ai": float(t_ai), "human": float(t_human)},
        "metadata": {
            "calibrated_at": datetime.now(timezone.utc).isoformat(),
            "metrics_scope": "Calibration-fit diagnostics; not held-out performance guarantees",
            "planned_window_documents": len(selected), "plain_window_documents": len(selected & eval_rows.keys()),
            "mixed_documents": len(mixed),
            "feature_sha256": {f"{name}{suffix}.jsonl": hashlib.sha256((args.features / f"{name}{suffix}.jsonl").read_bytes()).hexdigest()
                               for name in COMPONENTS for suffix in ("", "_windows")},
            "calibration_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [ROOT / "data/eval.jsonl", ROOT / "data/mixed.jsonl", ROOT / "data/window_ids.txt"]},
        },
    }
    out = args.output
    atomic_json(out, cal)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
