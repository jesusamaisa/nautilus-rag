import re

import pytest

from nautilus.parsing import Document, Section


class WordTokenizer:
    """Stand-in for the model tokenizer: one token per word, so tests need no download."""

    def __call__(self, text, **_):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]}


@pytest.fixture
def tokenizer():
    return WordTokenizer()


@pytest.fixture
def document():
    def section(title, topic, n):
        return (
            title
            + "\n"
            + " ".join(f"Sentence {i} talks about {topic} in detail." for i in range(n))
        )

    parts = [section("1 Sonar", "sonar", 12), section("2 Whales", "whales", 9)]
    text = parts[0] + "\n\n" + parts[1] + "\n"
    second = len(parts[0]) + 2
    return Document(
        "paper", text, [0, second], [Section(0, "1 Sonar"), Section(second, "2 Whales")], []
    )
