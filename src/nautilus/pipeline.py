"""From PDFs to an index: parse, cut, embed, with caching of the slow steps."""

import hashlib
import json
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from transformers import AutoTokenizer

from nautilus.chunking import Chunk, chunk
from nautilus.config import settings
from nautilus.corpus import Paper, load_manifest
from nautilus.models import EMBEDDINGS, Embedder
from nautilus.parsing import Document, parse


@lru_cache(maxsize=1)
def load_documents() -> dict[str, Document]:
    """Parse every paper of the manifest."""
    papers = load_manifest()
    missing = [p.id for p in papers if not p.path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} papers are missing; run `nautilus download`")
    return {p.id: parse(p.id, p.path) for p in papers}


@lru_cache(maxsize=1)
def tokenizer() -> Any:
    """The tokenizer that measures passage sizes; it loads without its model."""
    spec = EMBEDDINGS["e5-small"]
    return AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)


@lru_cache(maxsize=4)
def embedder(name: str) -> Embedder:
    """Load each embedding model once."""
    return Embedder(name)


def cached_vectors(
    name: str, texts: Sequence[str], encode: Callable[..., np.ndarray]
) -> np.ndarray:
    """Embed texts, or read the vectors of an earlier run with the same model and texts."""
    key = hashlib.sha256(json.dumps([EMBEDDINGS[name].revision, *texts]).encode()).hexdigest()[:20]
    path = settings.cache_dir / f"{name}-{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def passage_text(paper: Paper, piece: Chunk) -> str:
    """What the search sees: the passage under the title of its paper and section.

    A passage such as "The method reaches 0.71" does not say which paper or method it means.
    """
    return f"{paper.title}. {piece.section}\n{piece.text}"


def cut_corpus(method: str, size: int, overlap: int, model: str = "bge-m3") -> list[Chunk]:
    """Cut all documents with one method.

    All embedding models here share the XLM-RoBERTa tokenizer, so sizes mean the same for each.
    """

    def encode(texts: list[str]) -> np.ndarray:
        return cached_vectors(model, texts, lambda t: embedder(model).passages(t))

    out: list[Chunk] = []
    for document in load_documents().values():
        out += chunk(document, tokenizer(), method, size, overlap, encode)
    return out
