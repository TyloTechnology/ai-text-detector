"""Owenizer detector sentence splitting and windowing, with character offsets kept for highlighting."""
import re
from dataclasses import dataclass

# Abbreviations that end in a period but rarely end a sentence.
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "inc", "ltd",
    "co", "corp", "no", "vol", "fig", "approx", "dept", "est", "u.s", "u.k", "a.m", "p.m", "jan",
    "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "gen", "gov",
    "sen", "rep", "capt", "col", "lt", "sgt", "ave", "blvd", "mt", "ft",
}
_END = re.compile(r'[.!?]+["”’\')\]]*(?=\s+|$)')


@dataclass
class Sentence:
    text: str
    start: int
    end: int
    paragraph: int


def _is_abbreviation(text: str, dot_pos: int) -> bool:
    m = re.search(r"([A-Za-z.]+)\.$", text[: dot_pos + 1])
    if not m:
        return False
    word = m.group(1).lower().rstrip(".")
    if word in _ABBREV:
        return True
    # Single initials such as "J." in "J. R. R. Tolkien".
    return len(word) == 1 and word.isalpha() and text[m.start(1)].isupper()


def split_sentences(text: str) -> list[Sentence]:
    """Split text into sentences, treating blank lines and headings as hard boundaries."""
    sentences: list[Sentence] = []
    paragraph = 0
    for block in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        raw = block.group(0)
        if not raw.strip():
            continue
        offset = block.start()
        start = 0
        for m in _END.finditer(raw):
            end = m.end()
            if raw[m.start()] == "." and m.end() - m.start() == 1 and _is_abbreviation(raw, m.start()):
                continue
            # A decimal number like 3.5 is not a boundary; _END already requires trailing space.
            nxt = raw[end:].lstrip()
            if nxt and nxt[0].islower():
                continue
            _append(sentences, raw, offset, start, end, paragraph)
            start = end
        _append(sentences, raw, offset, start, len(raw), paragraph)
        paragraph += 1
    return sentences


def _append(out: list[Sentence], raw: str, offset: int, start: int, end: int, paragraph: int) -> None:
    chunk = raw[start:end]
    stripped = chunk.strip()
    if not stripped:
        return
    lead = len(chunk) - len(chunk.lstrip())
    s = offset + start + lead
    out.append(Sentence(stripped, s, s + len(stripped), paragraph))


def is_prose(sentence: Sentence) -> bool:
    """Headings, list bullets and very short fragments aren't scored, as with Turnitin's qualifying text."""
    t = sentence.text
    if t.startswith("#") or re.match(r"^([-*•]|\d+[.)])\s", t):
        return False
    return len(t.split()) >= 4


def windows(sentences: list[Sentence], target_words: int = 90, max_sentences: int = 6) -> list[tuple[int, int]]:
    """Overlapping windows of consecutive sentences, one starting at each sentence.

    Each window grows until it has about target_words words, so a short sentence is always judged
    with some surrounding context. Returns (first, last_exclusive) index pairs.
    """
    n = len(sentences)
    lens = [len(s.text.split()) for s in sentences]
    out = set()
    for i in range(n):
        j, words = i, 0
        while j < n and words < target_words and j - i < max_sentences:
            words += lens[j]
            j += 1
        # Near the end, extend backward so the window still has enough context.
        while i > 0 and words < target_words and j - i < max_sentences:
            i -= 1
            words += lens[i]
        out.add((i, j))
    return sorted(out)
