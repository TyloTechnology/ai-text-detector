"""Owenizer detector stylometric signals. These explain a score; the trained models do most of the detecting."""
import math
import re
import statistics

from .text import split_sentences

# Words and phrases that chat-tuned models use far more often than people do.
LLM_MARKERS = [
    "delve", "tapestry", "testament", "underscore", "underscores", "pivotal", "multifaceted",
    "intricate", "realm", "landscape", "foster", "fostering", "navigate", "navigating", "crucial",
    "additionally", "furthermore", "moreover", "overall", "ultimately", "notably", "essential",
    "vital", "significant", "significantly", "various", "numerous", "enhance", "ensure",
    "showcase", "seamless", "robust", "comprehensive", "valuable", "meaningful", "resonate",
    "embark", "journey", "in conclusion", "in summary", "it is important to", "plays a crucial role",
    "plays an important role", "a sense of", "not only", "on the other hand", "that said",
]
_MARKER_RE = re.compile(r"\b(" + "|".join(re.escape(m) for m in LLM_MARKERS) + r")\b", re.I)
_WORD = re.compile(r"[A-Za-z']+")


def style_features(text: str) -> dict:
    sents = split_sentences(text)
    lengths = [len(s.text.split()) for s in sents] or [0]
    words = _WORD.findall(text)
    n = max(len(words), 1)
    mean_len = statistics.mean(lengths)
    sd_len = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0
    lower = [w.lower() for w in words]
    # Moving-average type-token ratio over 50-word windows, robust to text length.
    win = 50
    if len(lower) > win:
        ttr = statistics.mean(len(set(lower[i : i + win])) / win for i in range(0, len(lower) - win + 1, 10))
    else:
        ttr = len(set(lower)) / n
    return {
        "sent_len_mean": mean_len,
        "sent_len_cv": sd_len / mean_len if mean_len else 0.0,
        "ttr": ttr,
        "markers_per_100w": 100 * len(_MARKER_RE.findall(text)) / n,
        "contractions_per_100w": 100 * sum(1 for w in words if "'" in w[1:-1]) / n,
        "commas_per_sent": text.count(",") / max(len(sents), 1),
        "lowercase_starts": sum(1 for s in sents if s.text[:1].islower()) / max(len(sents), 1),
        "log_words": math.log(n),
    }


def marker_hits(text: str) -> list[str]:
    return [m.group(0) for m in _MARKER_RE.finditer(text)]
