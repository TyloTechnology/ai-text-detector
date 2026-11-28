"""Owenizer detector model wrappers: pretrained AI-text classifiers and a zero-shot Binoculars scorer."""
import math
import os
import re

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel

torch.set_num_threads(int(os.environ.get("OWENIZER_DETECTOR_THREADS", max(1, (os.cpu_count() or 2) // 2))))


def classifier_device(value=None):
    """Explicit placement only: a requested CUDA device must never fall back to CPU."""
    raw = os.environ.get("OWENIZER_DETECTOR_DEVICE", "cpu") if value is None else value
    raw = raw.strip().lower()
    if raw != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", raw):
        raise ValueError("OWENIZER_DETECTOR_DEVICE must be cpu, cuda or cuda:N")
    device = torch.device(raw)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError("Requested CUDA device index is unavailable")
    return device


DEVICE = classifier_device()
if DEVICE.type == "cuda":
    # Keep FP32 as the first GPU baseline; faster/lower precision needs separate validation.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

CLASSIFIERS = {
    # ModernBERT-large, 2026, trained on DACTYL 2.0 + LLMTrace + MAGA-Bench. Single sigmoid logit.
    # Revision is pinned to the exact weights the published calibration was produced with.
    "vanguard": {"repo": "ShantanuT01/vanguard-ai-text-detector", "revision": "823061be63b90f2b42f64ac1e1f82772e872533b", "kind": "single_logit", "max_len": 1024},
    # DeBERTa-v3-large fine-tuned on RAID. Mean pooling + linear head, single sigmoid logit.
    # Revision is pinned to the exact weights the published calibration was produced with.
    "desklib": {"repo": "desklib/ai-text-detector-v1.01", "revision": "5fdea974cd4287c61674951ec78803aa274e2fb7", "kind": "desklib", "max_len": 768},
    # Not part of the calibrated ensemble and not revision-pinned; pin before using for any published result.
    "desklib_academic": {"repo": "desklib/ai-text-detector-academic-v1.01", "kind": "desklib", "max_len": 768},
    # RoBERTa-base trained on RAID with hard-negative mining. Two-class softmax.
    "tmr": {"repo": "Oxidane/tmr-ai-text-detector", "kind": "two_class", "max_len": 512},
}


class DesklibModel(PreTrainedModel):
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.classifier(pooled)


class Classifier:
    """Returns a logit per text, where higher means more likely AI.

    Texts longer than the model's window are split into token chunks and the chunk logits are
    averaged, weighted by chunk length.
    """

    def __init__(self, name: str, dtype=torch.float32):
        spec = CLASSIFIERS[name]
        self.name, self.kind, self.max_len = name, spec["kind"], spec["max_len"]
        self.device = DEVICE
        revision = spec.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=revision)
        if self.kind == "desklib":
            self.model = DesklibModel.from_pretrained(spec["repo"], revision=revision, dtype=dtype)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(spec["repo"], revision=revision, dtype=dtype)
        self.model.to(self.device).eval()

    def _chunks(self, text: str) -> list[tuple[str, int]]:
        """Split text into (chunk text, token count) pieces that fit the model window."""
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        room = self.max_len - 2
        if len(offsets) <= room:
            return [(text, len(offsets))]
        n = math.ceil(len(offsets) / room)
        size = math.ceil(len(offsets) / n)
        out = []
        for i in range(0, len(offsets), size):
            span = offsets[i : i + size]
            out.append((text[span[0][0] : span[-1][1]], len(span)))
        return out

    @torch.inference_mode()
    def logits(self, texts: list[str], batch_tokens: int = 4096) -> list[float]:
        pieces = []  # (text index, chunk text, token count)
        for i, t in enumerate(texts):
            pieces.extend((i, c, n) for c, n in self._chunks(t))
        order = sorted(range(len(pieces)), key=lambda k: pieces[k][2])
        out = [0.0] * len(pieces)
        k = 0
        while k < len(order):
            bs = max(1, batch_tokens // (pieces[order[k]][2] + 2))
            idx = order[k : k + bs]
            enc = self.tokenizer([pieces[j][1] for j in idx], padding=True, truncation=True,
                                 max_length=self.max_len, return_tensors="pt")
            raw = self._forward(enc["input_ids"], enc["attention_mask"])
            for r, j in enumerate(idx):
                out[j] = raw[r]
            k += len(idx)
        sums, weights = [0.0] * len(texts), [0.0] * len(texts)
        for (i, _, n), logit in zip(pieces, out):
            sums[i] += logit * n
            weights[i] += n
        return [s / w if w else 0.0 for s, w in zip(sums, weights)]

    def _forward(self, input_ids, mask) -> list[float]:
        input_ids, mask = input_ids.to(self.device), mask.to(self.device)
        if self.kind == "desklib":
            return self.model(input_ids, mask).float().view(-1).tolist()
        logits = self.model(input_ids=input_ids, attention_mask=mask).logits.float()
        if self.kind == "single_logit":
            return logits.view(-1).tolist()
        # Two-class softmax: the AI-vs-human log-odds is the logit difference.
        return (logits[:, 1] - logits[:, 0]).tolist()


class Binoculars:
    """Zero-shot detector (Hans et al., 2024) with a small base/instruct model pair.

    For each token it records the performer's surprise at the real token (log-perplexity) and the
    cross-entropy between the observer's and performer's predictions. AI text is unusually
    predictable relative to how predictable *any* text is in that context, so a low ratio of the
    two means AI. The same pass also gives Fast-DetectGPT's sampling-discrepancy statistics.
    """

    def __init__(self, observer="Qwen/Qwen2.5-0.5B", performer="Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.bfloat16):
        if DEVICE.type != "cpu":
            raise RuntimeError("CUDA is supported only for the calibrated classifier ensemble, not Binoculars")
        self.tokenizer = AutoTokenizer.from_pretrained(observer)
        self.observer = AutoModelForCausalLM.from_pretrained(observer, dtype=dtype).eval()
        self.performer = AutoModelForCausalLM.from_pretrained(performer, dtype=dtype).eval()
        self.bos = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")

    @torch.inference_mode()
    def token_stats(self, text: str, window: int = 512, context: int = 64) -> dict:
        """Per-token statistics with character offsets, scored in overlapping windows."""
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        stats = {k: [] for k in ("nll", "xent", "mean", "var")}
        pos = 0
        while pos < len(ids):
            start = max(0, pos - context)
            chunk = ids[start : start + window]
            x = torch.tensor([[self.bos] + chunk])
            obs = self.observer(x).logits[0, :-1].float()
            perf = self.performer(x).logits[0, :-1].float()
            target = x[0, 1:]
            perf_lp = torch.log_softmax(perf, -1)
            obs_p = torch.softmax(obs, -1)
            nll = -perf_lp.gather(1, target[:, None])[:, 0]
            xent = -(obs_p * perf_lp).sum(-1)
            mean = (obs_p * perf_lp).sum(-1)
            var = (obs_p * perf_lp.square()).sum(-1) - mean.square()
            skip = pos - start  # tokens that were only context
            for key, val in (("nll", nll), ("xent", xent), ("mean", mean), ("var", var)):
                stats[key].extend(val[skip:].tolist())
            pos = start + len(chunk)
            del obs, perf, perf_lp, obs_p
        stats["offsets"] = [tuple(o) for o in offsets]
        return stats


def span_features(stats: dict, lo: int, hi: int) -> dict | None:
    """Binoculars and Fast-DetectGPT scores over tokens whose characters fall in [lo, hi)."""
    idx = [i for i, (a, b) in enumerate(stats["offsets"]) if a >= lo and b <= hi]
    if len(idx) < 8:
        return None
    nll = sum(stats["nll"][i] for i in idx)
    xent = sum(stats["xent"][i] for i in idx)
    mean = sum(stats["mean"][i] for i in idx)
    var = sum(stats["var"][i] for i in idx)
    return {
        "binoculars": nll / max(xent, 1e-6),
        # Fast-DetectGPT's discrepancy, divided by sqrt(n) so short and long spans are comparable.
        "fastdetect": (-nll - mean) / math.sqrt(max(var, 1e-6)) / math.sqrt(len(idx)),
        "logppl": nll / len(idx),
    }
