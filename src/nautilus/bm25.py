"""BM25 keyword search."""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

TOKEN = re.compile(r"[^\W_]+(?:[-.][^\W_]+)*")
ENGLISH = """a an and are as at be been but by can do does for from had has have how in into is it
its of on or our such than that the their them then there these they this those to was we were what
when where which while who why will with would"""
TURKISH = """acaba ama ancak ait bir biri bu buna bunu da daha de değil diye en gibi göre hangi
hangisi hangileri için ile ise kaç kadar ki mı mi mu mü ne neden nedir neler nasıl nerede olan
olarak olur oldu şu ve veya ya yani çok"""
STOPWORDS = frozenset(ENGLISH.split() + TURKISH.split())


def tokenize(text: str) -> list[str]:
    """Lower-case words; a hyphenated term also counts as its parts, and plurals lose their s."""
    out = []
    for word in TOKEN.findall(text.replace("İ", "i")):
        word = word.lower()
        for item in {word, *re.split(r"[-.]", word)}:
            if len(item) > 1 and item not in STOPWORDS:
                out.append(_singular(item))
    return out


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


class BM25:
    """Okapi BM25 over an inverted index."""

    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        """Index the passages."""
        counts = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1.0)) if len(texts) else lengths
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for row, count in enumerate(counts):
            for word, n in count.items():
                postings[word].append((row, n))
        self.size = len(texts)
        self.index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for word, entries in postings.items():
            rows = np.array([r for r, _ in entries])
            tf = np.array([n for _, n in entries], dtype=np.float64)
            idf = np.log(1 + (self.size - len(entries) + 0.5) / (len(entries) + 0.5))
            self.index[word] = (rows, idf * tf * (k1 + 1) / (tf + norm[rows]))

    def scores(self, question: str) -> np.ndarray:
        """Score of every passage; 0 means no shared word."""
        out = np.zeros(self.size)
        for word in set(tokenize(question)):
            if word in self.index:
                rows, weights = self.index[word]
                out[rows] += weights
        return out
