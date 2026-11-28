"""Compare Owenizer detector components and ensembles on data/eval.jsonl with leave-one-source-out validation.

Holding out a whole source (a generator, or a kind of human writing) and training on the rest
asks the question that matters: how does the Owenizer detector do on text unlike anything it was tuned on?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from owenizer_detector.style import style_features  # noqa: E402

CLASSIFIERS = ["vanguard", "desklib", "desklib_academic", "tmr"]
ZERO_SHOT = ["binoculars", "fastdetect", "logppl"]
STYLE = ["sent_len_cv", "ttr", "markers_per_100w", "contractions_per_100w", "commas_per_sent", "lowercase_starts"]


def group_of(source: str) -> str:
    if source.startswith("beemo_") and source not in ("beemo_human", "beemo_gpt4o_rewrite"):
        return "beemo_open_models"
    return source


def load() -> pd.DataFrame:
    rows = [json.loads(l) for l in open(ROOT / "data" / "eval.jsonl")]
    df = pd.DataFrame(rows).set_index("id")
    feats = ROOT / "data" / "features"
    for c in CLASSIFIERS:
        p = feats / f"{c}.jsonl"
        if p.exists():
            df[c] = pd.Series({r["id"]: r["doc"] for r in map(json.loads, open(p))})
    p = feats / "binoculars_windows.jsonl"
    if p.exists():
        for r in map(json.loads, open(p)):
            for k, v in (r["doc"] or {}).items():
                df.loc[r["id"], k] = v
    for k in STYLE:
        df[k] = [style_features(t)[k] for t in df.text]
    df["group"] = df.source.map(group_of)
    return df


def report(name: str, score: pd.Series, df: pd.DataFrame, fpr_targets=(0.01, 0.05)) -> dict:
    y = df.label.values
    s = score.values
    out = {"name": name, "auroc": roc_auc_score(y, s)}
    human = np.sort(s[y == 0])
    for f in fpr_targets:
        thr = np.quantile(human, 1 - f)
        out[f"tpr@{int(f * 100)}%fpr"] = float((s[y == 1] > thr).mean())
    thr = np.quantile(human, 0.95)
    out["per_source@5%fpr"] = {g: float((score[df.group == g] > thr).mean()) for g in sorted(df.group.unique())}
    return out


def logo_predict(df: pd.DataFrame, cols: list[str], C: float = 1.0) -> pd.Series:
    """Out-of-group predictions: each group is scored by a model trained on all other groups."""
    pred = pd.Series(index=df.index, dtype=float)
    for g in df.group.unique():
        test = df.group == g
        train = ~test
        if df[train].label.nunique() < 2:
            continue
        sc = StandardScaler().fit(df.loc[train, cols])
        lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        lr.fit(sc.transform(df.loc[train, cols]), df.loc[train, "label"])
        pred[test] = lr.decision_function(sc.transform(df.loc[test, cols]))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-unverified", action="store_true",
                    help="keep Beemo's human answers (collected 2023, some read as AI) and pre-1940 literature")
    args = ap.parse_args()
    df = load()
    if not args.keep_unverified:
        df = df[~df.source.isin(["literature_pre1940", "beemo_human"])]
    avail = [c for c in CLASSIFIERS + ZERO_SHOT if c in df and df[c].notna().all()]
    print(f"{len(df)} docs ({int(df.label.sum())} AI). components with complete features: {avail}\n")

    results = []
    for c in avail:
        sign = -1 if c in ("binoculars", "logppl") else 1  # lower perplexity ratio means AI
        results.append(report(c, sign * df[c], df))
    for c in STYLE:
        results.append(report(f"style:{c}", df[c], df))

    combos = {
        "LR all classifiers": [c for c in CLASSIFIERS if c in avail],
        "LR zero-shot": [c for c in ZERO_SHOT if c in avail],
        "LR classifiers + zero-shot": [c for c in CLASSIFIERS + ZERO_SHOT if c in avail],
        "LR classifiers + zero-shot + style": [c for c in CLASSIFIERS + ZERO_SHOT if c in avail] + STYLE,
        "LR vanguard + desklib + binoculars": [c for c in ("vanguard", "desklib", "binoculars", "fastdetect") if c in avail],
    }
    for name, cols in combos.items():
        if len(cols) < 2:
            continue
        pred = logo_predict(df, cols)
        ok = pred.notna()
        results.append(report(name + " (LOSO)", pred[ok], df[ok]))

    table = pd.DataFrame([{k: v for k, v in r.items() if k != "per_source@5%fpr"} for r in results]).set_index("name")
    print(table.round(3).to_string())
    print("\nDetection rate per group at a 5% false-positive threshold (human groups show their false-positive rate):")
    per = pd.DataFrame({r["name"]: r["per_source@5%fpr"] for r in results if not r["name"].startswith("style:")})
    print(per.round(2).to_string())


if __name__ == "__main__":
    main()
