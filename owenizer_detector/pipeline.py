"""Owenizer detector pipeline: document-level AI probability plus per-sentence probabilities."""
import gc
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .style import marker_hits, style_features
from .text import Sentence, is_prose, split_sentences, windows

CALIBRATION = Path(__file__).with_name("calibration.json")


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(min(x, 40), -40)))


def _linear(model: dict, feats: dict) -> float:
    z = model["intercept"]
    for name, mu, sd, w in zip(model["features"], model["mean"], model["scale"], model["coef"]):
        z += w * (feats[name] - mu) / sd
    return z


@dataclass
class SentenceResult:
    text: str
    start: int
    end: int
    ai_probability: float | None  # None for headings, bullets and fragments that aren't scored


@dataclass
class Result:
    ai_probability: float
    verdict: str
    confidence: str
    ai_share: float  # share of scored words in sentences judged AI
    words: int
    sentences: list[SentenceResult]
    signals: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["sentences"] = [s.__dict__ for s in self.sentences]
        return d


class OwenizerDetector:
    def __init__(self, calibration: Path = CALIBRATION, keep_loaded: bool = False):
        self.cal = json.loads(Path(calibration).read_text())
        self.keep_loaded = keep_loaded
        self._models = {}

    def _model(self, name):
        if name not in self._models:
            from .models import Binoculars, Classifier

            self._models[name] = Binoculars() if name == "binoculars" else Classifier(name)
        return self._models[name]

    def _release(self, name):
        if not self.keep_loaded:
            self._models.pop(name, None)
            gc.collect()

    def detect(self, text: str) -> Result:
        from .models import span_features

        all_sents = split_sentences(text)
        prose = [s for s in all_sents if is_prose(s)]
        wins = windows(prose)
        win_texts = [" ".join(s.text for s in prose[i:j]) for i, j in wins]
        doc_feats: dict = style_features(text)
        win_feats: list[dict] = [{} for _ in wins]

        for name in self.cal["classifiers"]:
            # Keep the long document out of short sentence-window padding batches.
            # Both paths retain the classifier's original chunking and aggregation.
            model = self._model(name)
            logits = model.logits([text])
            if win_texts:
                logits.extend(model.logits(win_texts))
            del model  # Let _release unload before the next classifier is loaded.
            self._release(name)
            doc_feats[name] = logits[0]
            for wf, lg in zip(win_feats, logits[1:]):
                wf[name] = lg

        if self.cal.get("binoculars"):
            stats = self._model("binoculars").token_stats(text)
            self._release("binoculars")
            doc_feats.update(span_features(stats, 0, len(text)) or {})
            for wf, (i, j) in zip(win_feats, wins):
                wf.update(span_features(stats, prose[i].start, prose[j - 1].end) or {})

        p_doc = _sigmoid(_linear(self.cal["doc"], doc_feats))

        # Each sentence averages the log-odds of every window that covers it (Turnitin-style).
        wm = self.cal["window"]
        sums, counts = [0.0] * len(prose), [0] * len(prose)
        for wf, (i, j) in zip(win_feats, wins):
            if not all(k in wf for k in wm["features"]):
                continue  # window too short for the zero-shot statistics
            z = _linear(wm, wf)
            for k in range(i, j):
                sums[k] += z
                counts[k] += 1
        prose_prob = {id(s): _sigmoid(sums[k] / counts[k]) if counts[k] else None for k, s in enumerate(prose)}
        sentences = [SentenceResult(s.text, s.start, s.end, prose_prob.get(id(s))) for s in all_sents]

        scored = [(len(s.text.split()), s.ai_probability) for s in sentences if s.ai_probability is not None]
        total = sum(w for w, _ in scored) or 1
        ai_share = sum(w for w, p in scored if p >= 0.5) / total
        words = len(text.split())
        verdict, confidence = self._verdict(p_doc, scored)

        warnings = []
        if words < 150:
            warnings.append(f"Only {words} words. Scores on short texts are unreliable (Turnitin won't score under 300).")
        signals = {
            "components": {k: round(_sigmoid(doc_feats[k]), 3) for k in self.cal["classifiers"]},
            "binoculars": doc_feats.get("binoculars"),
            "perplexity": math.exp(doc_feats["logppl"]) if "logppl" in doc_feats else None,
            "sentence_length_variation": doc_feats["sent_len_cv"],
            "llm_phrases": sorted(set(h.lower() for h in marker_hits(text))),
        }
        return Result(p_doc, verdict, confidence, ai_share, words, sentences, signals, warnings)

    def _verdict(self, p: float, scored: list[tuple[int, float]]) -> tuple[str, str]:
        t = self.cal["thresholds"]
        total = sum(w for w, _ in scored) or 1
        hi = sum(w for w, q in scored if q >= 0.8) / total
        lo = sum(w for w, q in scored if q < 0.2) / total
        if p >= t["ai"] and lo < 0.25:
            label = "AI-generated"
        elif p < t["human"] and hi < 0.25:
            label = "Human-written"
        else:
            label = "Mixed"
        if label == "Mixed":
            conf = "moderate" if (hi >= 0.25 and lo >= 0.25) else "low"
        else:
            margin = p if label == "AI-generated" else 1 - p
            conf = "high" if margin >= 0.9 else "moderate"
        return label, conf
