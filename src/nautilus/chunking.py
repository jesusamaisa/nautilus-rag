"""Four ways to cut a document into passages.

Every method returns spans of the same text instead of new strings. A gold passage of the question
set is a span too, so one question set can score all methods.
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from nautilus.parsing import Document

Span = tuple[int, int]
Encoder = Callable[[list[str]], np.ndarray]
SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-ZÇĞİÖŞÜ0-9])|\n+")
ABBREVIATION = re.compile(
    r"(?:\b(?:Fig|Figs|Eq|Eqs|Sec|Tab|Ref|Refs|Dr|Prof|vs|cf|al|approx|No|resp)|e\.g|i\.e|\b[A-Z])\.$"
)
METHODS = ("fixed", "recursive", "heading", "semantic")


@dataclass(frozen=True)
class Chunk:
    """A passage and where it comes from."""

    doc: str
    start: int
    end: int
    text: str
    page: int
    section: str


class TokenCounter:
    """Character offsets of the tokens of one text."""

    def __init__(self, tokenizer: object, text: str) -> None:
        """Tokenise the whole text once."""
        encoded = tokenizer(  # type: ignore[operator]
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        offsets = [(a, b) for a, b in encoded["offset_mapping"] if b > a]
        self.starts = np.array([a for a, _ in offsets], dtype=np.int64)
        self.ends = np.array([b for _, b in offsets], dtype=np.int64)

    def __len__(self) -> int:
        """Number of tokens."""
        return len(self.starts)

    def count(self, start: int, end: int) -> int:
        """Tokens that begin inside the span."""
        return int(np.searchsorted(self.starts, end) - np.searchsorted(self.starts, start))


def sentences(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    """Split a stretch of text into sentence spans."""
    end = len(text) if end is None else end
    spans, begin = [], start
    for match in SENTENCE_END.finditer(text, start, end):
        if "\n" not in match.group() and ABBREVIATION.search(text, begin, match.start()):
            continue
        if text[begin : match.start()].strip():
            spans.append((begin, match.start()))
        begin = match.end()
    if text[begin:end].strip():
        spans.append((begin, end))
    return spans


def _hard_split(span: Span, tokens: TokenCounter, size: int) -> list[Span]:
    """Cut a sentence that alone exceeds the limit, such as a table without full stops."""
    first = int(np.searchsorted(tokens.starts, span[0]))
    last = int(np.searchsorted(tokens.starts, span[1]))
    if last - first <= size:
        return [span]
    return [
        (int(tokens.starts[i]), int(tokens.ends[min(i + size, last) - 1]))
        for i in range(first, last, size)
    ]


def pack(parts: Iterable[Span], tokens: TokenCounter, size: int, overlap: int) -> list[Span]:
    """Fill passages with whole sentences; the last ones are repeated in the next passage."""
    units = [
        (span, tokens.count(*span)) for part in parts for span in _hard_split(part, tokens, size)
    ]
    out: list[Span] = []
    current: list[tuple[Span, int]] = []
    total = 0
    for unit in units:
        if current and total + unit[1] > size:
            out.append((current[0][0][0], current[-1][0][1]))
            while current and (total > overlap or total + unit[1] > size):
                total -= current.pop(0)[1]
        current.append(unit)
        total += unit[1]
    if current:
        out.append((current[0][0][0], current[-1][0][1]))
    return out


def fixed(tokens: TokenCounter, size: int, overlap: int) -> list[Span]:
    """Windows of equal token length, blind to sentences."""
    out = []
    for first in range(0, max(len(tokens) - overlap, 1), size - overlap):
        last = min(first + size, len(tokens)) - 1
        out.append((int(tokens.starts[first]), int(tokens.ends[last])))
    return out


def by_heading(doc: Document, tokens: TokenCounter, size: int, overlap: int) -> list[Span]:
    """Sentences packed inside one section; a passage never crosses a section border."""
    borders = sorted({0, *(s.start for s in doc.sections), len(doc.text)})
    out = []
    for start, end in zip(borders, borders[1:], strict=False):
        out += pack(sentences(doc.text, start, end), tokens, size, overlap)
    return out


def semantic(
    doc: Document, tokens: TokenCounter, size: int, encode: Encoder, percentile: float = 20
) -> list[Span]:
    """Cut where neighbouring sentences are least alike, then enforce the size limit."""
    parts = sentences(doc.text)
    if len(parts) < 3:
        return pack(parts, tokens, size, 0)
    vectors = encode([doc.text[a:b] for a, b in parts])
    similarity = (vectors[:-1] * vectors[1:]).sum(axis=1)
    limit = np.percentile(similarity, percentile)
    out, group = [], [parts[0]]
    for part, value in zip(parts[1:], similarity, strict=True):
        if value < limit and tokens.count(group[0][0], group[-1][1]) >= size // 4:
            out += pack(group, tokens, size, 0)
            group = []
        group.append(part)
    return out + pack(group, tokens, size, 0)


def chunk(
    doc: Document,
    tokenizer: object,
    method: str,
    size: int,
    overlap: int,
    encode: Encoder | None = None,
) -> list[Chunk]:
    """Cut a document with one of ``METHODS``."""
    tokens = TokenCounter(tokenizer, doc.text)
    if method == "fixed":
        spans = fixed(tokens, size, overlap)
    elif method == "recursive":
        spans = pack(sentences(doc.text), tokens, size, overlap)
    elif method == "heading":
        spans = by_heading(doc, tokens, size, overlap)
    elif method == "semantic":
        if encode is None:
            raise ValueError("semantic chunking needs an encoder")
        spans = semantic(doc, tokens, size, encode)
    else:
        raise ValueError(f"unknown method {method!r}")
    chunks = []
    for start, end in spans:
        text = doc.text[start:end].strip()
        if len(text) >= 40:  # a lone heading or page fragment answers nothing
            start = doc.text.index(text, start)
            chunks.append(
                Chunk(
                    doc=doc.id,
                    start=start,
                    end=start + len(text),
                    text=text,
                    page=doc.page_of(start),
                    section=doc.section_of(start),
                )
            )
    return chunks
