"""Embedding model and cross-encoder reranker, both run with plain Transformers."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from nautilus.config import settings


@dataclass(frozen=True)
class EmbeddingSpec:
    """How a model wants its input and which vector represents a text."""

    repo: str
    revision: str
    dimensions: int
    max_tokens: int
    pooling: str  # "cls" or "mean"
    query_prefix: str = ""
    passage_prefix: str = ""


# Revisions are pinned so that the index and the reports stay reproducible.
EMBEDDINGS = {
    "bge-m3": EmbeddingSpec(
        "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 1024, 8192, "cls"
    ),
    "e5-base": EmbeddingSpec(
        "intfloat/multilingual-e5-base",
        "d128750597153bb5987e10b1c3493a34e5a4502a",
        768,
        512,
        "mean",
        "query: ",
        "passage: ",
    ),
    "e5-small": EmbeddingSpec(
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        384,
        512,
        "mean",
        "query: ",
        "passage: ",
    ),
}
RERANKER = ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")


def pick_device(name: str = "") -> torch.device:
    """Use the GPU when there is one, unless the settings say otherwise."""
    name = name or settings.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def _load(model_class: type, repo: str, revision: str, device: torch.device) -> torch.nn.Module:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model_class.from_pretrained(repo, revision=revision, dtype=dtype)  # type: ignore[attr-defined]
    return model.to(device).eval()


class Embedder:
    """Maps texts to unit vectors, so a dot product is the cosine similarity."""

    def __init__(self, name: str, device: str = "") -> None:
        """Load the model."""
        self.name, self.spec = name, EMBEDDINGS[name]
        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec.repo, revision=self.spec.revision)
        self.model = _load(AutoModel, self.spec.repo, self.spec.revision, self.device)

    @torch.inference_mode()
    def _encode(self, texts: list[str], max_tokens: int, batch_size: int) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out = np.empty((len(texts), self.spec.dimensions), dtype=np.float32)
        for first in range(0, len(order), batch_size):
            rows = order[first : first + batch_size]
            batch = self.tokenizer(
                [texts[i] for i in rows],
                padding=True,
                truncation=True,
                max_length=max_tokens,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state.float()
            if self.spec.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
            out[rows] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
        return out

    def passages(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Vectors of document passages."""
        prefixed = [self.spec.passage_prefix + t for t in texts]
        return self._encode(prefixed, min(self.spec.max_tokens, 1280), batch_size)

    def queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Vectors of questions."""
        return self._encode([self.spec.query_prefix + t for t in texts], 256, batch_size)


class Reranker:
    """Cross-encoder that reads question and passage together."""

    def __init__(self, device: str = "") -> None:
        """Load the model."""
        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(RERANKER[0], revision=RERANKER[1])
        self.model = _load(AutoModelForSequenceClassification, *RERANKER, self.device)

    @torch.inference_mode()
    def scores(
        self, question: str, passages: Sequence[str], batch_size: int = 16, max_tokens: int = 1024
    ) -> np.ndarray:
        """Relevance between 0 and 1 for every passage."""
        order = sorted(range(len(passages)), key=lambda i: -len(passages[i]))
        out = np.empty(len(passages), dtype=np.float32)
        for first in range(0, len(order), batch_size):
            rows = order[first : first + batch_size]
            batch = self.tokenizer(
                [question] * len(rows),
                [passages[i] for i in rows],
                padding=True,
                truncation="only_second",
                max_length=max_tokens,
                return_tensors="pt",
            ).to(self.device)
            out[rows] = torch.sigmoid(self.model(**batch).logits.float()[:, 0]).cpu().numpy()
        return out
