"""Turn a PDF into one clean text that still knows its pages and sections."""

import bisect
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

NUMBERED = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-H]\.)\s+[A-Z][^.;=]{2,80}$"
)
NAMED = re.compile(
    r"^(abstract|introduction|related works?|background|methods?|methodology|results?|discussion|"
    r"conclusions?|conclusions? and future work|experiments?|evaluation|limitations|future work|"
    r"materials and methods|results and discussion|acknowledge?ments?|references|bibliography|"
    r"appendix.{0,60}|supplementary materials?)[.:]?$",
    re.IGNORECASE,
)
END_MATTER = re.compile(r"^(?:\W|\d|[IVX]+\.)*(references|bibliography)[.:]?$", re.IGNORECASE)
SOFT_HYPHEN = "\u00ad"
APPENDIX = re.compile(r"^(?:[A-Z]\.?\s+)?(appendix|appendices|supplementary)\b", re.IGNORECASE)
WORD = re.compile(r"[^\W\d_]{2,}")


@dataclass(frozen=True)
class Section:
    """A heading and where its text starts."""

    start: int
    title: str


@dataclass(frozen=True)
class Document:
    """Clean text of a paper; every position in the project refers to ``text``."""

    id: str
    text: str
    page_starts: list[int]
    sections: list[Section]
    empty_pages: list[int]

    def page_of(self, position: int) -> int:
        """1-based page number of a character position."""
        return bisect.bisect_right(self.page_starts, position)

    def section_of(self, position: int) -> str:
        """Title of the section around a character position."""
        i = bisect.bisect_right([s.start for s in self.sections], position)
        return self.sections[i - 1].title if i else ""


def read_pages(path: Path) -> list[list[str]]:
    """Text lines of every page, in the reading order stored in the PDF."""
    pages = []
    with pdfium.PdfDocument(path) as pdf:
        for i in range(len(pdf)):
            page = pdf[i]
            text = page.get_textpage().get_text_range()
            pages.append([normalise(line) for line in text.splitlines()])
    return pages


def normalise(line: str) -> str:
    """Resolve ligatures and odd spaces; keep a mark where pdfium saw a word broken at line end."""
    line = line.replace("\ufffe", SOFT_HYPHEN).replace("\x02", SOFT_HYPHEN)
    line = unicodedata.normalize("NFKC", line)
    broken = line.rstrip().endswith(SOFT_HYPHEN)
    # Category C: control, format (the soft hyphen itself), private use and unassigned characters.
    line = "".join(" " if c == "\t" else c for c in line if c == "\t" or not _is_junk(c))
    return re.sub(r"\s+", " ", line).strip() + (SOFT_HYPHEN if broken else "")


def _is_junk(character: str) -> bool:
    return unicodedata.category(character)[0] == "C"


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower())


def drop_running_lines(pages: list[list[str]], edge: int = 3) -> list[list[str]]:
    """Remove headers, footers and page numbers: lines that recur at the edges of the pages."""
    counts: Counter[str] = Counter()
    for lines in pages:
        filled = [line for line in lines if line]
        counts.update({_shape(line) for line in filled[:edge] + filled[-edge:]})
    limit = max(3, len(pages) // 3)
    recurring = {shape for shape, n in counts.items() if n >= limit}
    out = []
    for lines in pages:
        filled = [line for line in lines if line]
        keep = []
        for i, line in enumerate(filled):
            at_edge = i < edge or i >= len(filled) - edge
            noise = _shape(line) in recurring or line.isdigit() or line.startswith("arXiv:")
            if not (at_edge and noise):
                keep.append(line)
        out.append(keep)
    return out


def is_heading(line: str) -> bool:
    """Whether a line looks like a section title of a paper."""
    if NAMED.match(line):
        return line[0].isupper()  # "evaluation." alone on a line is the end of a sentence
    if not NUMBERED.match(line) or " is with " in line or line.endswith((",", "-", SOFT_HYPHEN)):
        return False
    # Without a dot after the number it may also be an affiliation or a step of an algorithm.
    if re.match(r"\d+ ", line) and re.search(r"[,:]", line):
        return False
    return 1 <= len(WORD.findall(line)) <= 12


def join_lines(lines: list[str]) -> tuple[str, list[Section]]:
    """Undo line breaks inside paragraphs and note the headings."""
    parts: list[str] = []
    sections: list[Section] = []
    length = 0

    def add(piece: str) -> None:
        nonlocal length
        parts.append(piece)
        length += len(piece)

    for line in lines:
        previous = parts[-1] if parts else ""
        if is_heading(line):
            if previous and not previous.endswith("\n"):
                add("\n\n")
            sections.append(Section(length, line))
            add(line)
            add("\n")
        elif previous.endswith(SOFT_HYPHEN):
            parts[-1] = previous[:-1]
            length -= 1
            add(line)
        elif previous.endswith("-") and line[:1].islower() and previous[-2:-1].isalpha():
            # "high-" + "resolution" keeps its hyphen; pdfium marks real word breaks itself.
            add(line)
        elif not previous or previous.endswith("\n"):
            add(line)
        else:
            add(" ")
            add(line)
    return "".join(parts), sections


def drop_references(pages: list[list[str]]) -> list[list[str]]:
    """Leave out reference lists: they match many keywords and answer nothing."""
    out, skipping = [], False
    for number, lines in enumerate(pages):
        keep = []
        following_page = pages[number + 1] if number + 1 < len(pages) else []
        for i, line in enumerate(lines):
            if skipping:
                skipping = not APPENDIX.match(line)
            elif END_MATTER.match(line):
                # In a table of contents the word is not followed by numbered or dated entries.
                following = " ".join((lines[i + 1 :] + following_page)[:8])
                skipping = bool(re.search(r"\[1\]|\b(?:19|20)\d\d\b", following))
            if not skipping:
                keep.append(line)
        out.append(keep)
    return out


def parse(doc_id: str, path: Path) -> Document:
    """Read a PDF and drop running lines and the reference list."""
    raw = read_pages(path)
    pages = drop_references(drop_running_lines(raw))
    text, starts, sections = "", [], []
    for lines in pages:
        starts.append(len(text))
        body, found = join_lines(lines)
        sections += [Section(len(text) + s.start, s.title) for s in found]
        if body.endswith(SOFT_HYPHEN):  # a word that continues on the next page
            text += body[:-1]
        elif body:
            text += body if body.endswith("\n") else body + "\n"
    # Pages without text are scans or full-page figures; they are reported, not silently lost.
    empty = [n for n, lines in enumerate(raw, 1) if len(WORD.findall(" ".join(lines))) < 5]
    return Document(doc_id, text, starts, sections, empty)
