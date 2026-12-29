import numpy as np
import pytest

from nautilus.chunking import METHODS, TokenCounter, chunk, sentences
from nautilus.parsing import Document


def encode(texts):
    return np.array([[1.0, 0.0] if "sonar" in t.lower() else [0.0, 1.0] for t in texts])


@pytest.mark.parametrize("method", METHODS)
def test_passages_cover_the_text_and_respect_the_limit(document, tokenizer, method):
    chunks = chunk(document, tokenizer, method, 40, 8, encode)
    tokens = TokenCounter(tokenizer, document.text)
    covered = np.zeros(len(document.text), bool)
    for c in chunks:
        assert document.text[c.start : c.end] == c.text
        assert tokens.count(c.start, c.end) <= 40
        covered[c.start : c.end] = True
    missed = "".join(ch for ch, ok in zip(document.text, covered, strict=True) if not ok)
    assert not missed.strip()


def test_neighbours_share_whole_sentences(document, tokenizer):
    chunks = chunk(document, tokenizer, "recursive", 40, 10)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:], strict=False))
    assert all(c.text.startswith(("Sentence", "1 Sonar", "2 Whales")) for c in chunks)


def test_heading_method_never_mixes_sections(document, tokenizer):
    border = document.sections[1].start
    for c in chunk(document, tokenizer, "heading", 400, 0):
        assert c.end <= border or c.start >= border


def test_semantic_method_cuts_at_the_change_of_topic(document, tokenizer):
    chunks = chunk(document, tokenizer, "semantic", 200, 0, encode)
    assert not any("sonar" in c.text and "whales" in c.text for c in chunks)


def test_page_and_section_are_those_of_the_first_character(document, tokenizer):
    last = chunk(document, tokenizer, "heading", 40, 0)[-1]
    assert (last.page, last.section) == (2, "2 Whales")


def test_overlong_sentence_is_split(tokenizer):
    long = Document("x", "word " * 100, [0], [], [])
    assert len(chunk(long, tokenizer, "recursive", 30, 5)) == 4


def test_abbreviations_do_not_end_a_sentence():
    text = "See Fig. 3 for details. It works, e.g. In water. Şimdi bitti."
    assert [text[a:b] for a, b in sentences(text)] == [
        "See Fig. 3 for details.",
        "It works, e.g. In water.",
        "Şimdi bitti.",
    ]
