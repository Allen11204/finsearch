"""Locate Items 1, 1A and 7 in the text of a 10-K.

Shared by ingestion/download.py and ingestion/extract_sections.py
"""
from __future__ import annotations

import re

MIN_SECTION_CHARS = 1000   # sections shorter than this are flagged for manual review

# key -> label used in passage records ("section") and in ids ("Item1A")
SECTION_LABELS = {"item_1": "Item 1", "item_1a": "Item 1A", "item_7": "Item 7"}

_SEP = r"[\s.:\u2013\u2014\-]*"


def _heading(item: str, title: str) -> str:
    return rf"item\s*{item}\b{_SEP}(?:{title})"


_RISK = r"risk\s+factors"
_RULES = {
    "item_1": (_heading("1", "business"), _heading("1A", _RISK)),
    "item_1a": (_heading("1A", _RISK),
                _heading("(?:1B|1C|2)", r"unresolved|cybersecurity|properties")),
    "item_7": (_heading("7", r"management\W{0,2}s\s+discussion"),
               _heading("(?:7A|8)", r"quantitative|financial\s+statements")),
}
SECTION_RULES = {k: (re.compile(a, re.IGNORECASE), re.compile(b, re.IGNORECASE))
                 for k, (a, b) in _RULES.items()}

# Text just before a match that marks it as a cross-reference rather than a heading:
# an opening quote/parenthesis, or words like 'see', 'in', 'under', 'refer to' (+ optional "Part II,").
_XREF_RE = re.compile(
    r"(?:[\u201c\u2018\"'(]\s*$)|"
    r"(?:\b(?:see|in|under|to|and|of|with|also)\W{0,3}(?:part\s+[ivx]+\W{0,3})?$)",
    re.IGNORECASE)


def _is_cross_reference(text: str, pos: int) -> bool:
    return bool(_XREF_RE.search(text[max(0, pos - 40):pos]))


def find_sections(text: str) -> dict[str, tuple[int, int] | None]:
    """Return {key: (start, end)} character offsets for each section, or None if not found.

    Table-of-contents entries and cross-references can also look like headings, so every
    candidate start is measured and the longest span wins.
    """
    spans: dict[str, tuple[int, int] | None] = {}
    for key, (start_re, end_re) in SECTION_RULES.items():
        starts = [m.start() for m in start_re.finditer(text) if not _is_cross_reference(text, m.start())]
        ends = [m.start() for m in end_re.finditer(text) if not _is_cross_reference(text, m.start())]
        best = None
        for st in starts:
            en = next((e for e in ends if e > st), None)
            if en is not None and (best is None or en - st > best[1] - best[0]):
                best = (st, en)
        spans[key] = best
    return spans


def measure_sections(text: str) -> dict[str, int | None]:
    #Length in characters of each section, or None if it can't be found.
    return {k: (None if v is None else v[1] - v[0]) for k, v in find_sections(text).items()}
