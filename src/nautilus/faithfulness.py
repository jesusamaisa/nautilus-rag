"""Check answers against their sources with a language inference model."""

from collections.abc import Sequence

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nautilus.answer import Sentence
from nautilus.chunking import sentences
from nautilus.models import _load, pick_device

NLI = (
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "b5113eb38ab63efdd7f280f8c144ea8b13f978ce",
)


def windows(text: str, size: int = 3) -> list[str]:
    """Overlapping groups of sentences; the model judges short premises better than long ones."""
    spans = sentences(text)
    if len(spans) <= size:
        return [text]
    return [text[spans[i][0] : spans[i + size - 1][1]] for i in range(len(spans) - size + 1)]


class SupportChecker:
    """Probability that a passage entails a statement, also across languages."""

    def __init__(self, device: str = "") -> None:
        """Load the model."""
        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(NLI[0], revision=NLI[1])
        self.model = _load(AutoModelForSequenceClassification, *NLI, self.device)
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entailment = labels["entailment"]

    @torch.inference_mode()
    def support(self, statement: str, passages: Sequence[str], batch_size: int = 32) -> float:
        """Best entailment probability over all windows of the passages."""
        premises = [w for p in passages for w in windows(p)]
        best = 0.0
        for first in range(0, len(premises), batch_size):
            part = premises[first : first + batch_size]
            batch = self.tokenizer(
                part,
                [statement] * len(part),
                padding=True,
                truncation="only_first",
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            probability = self.model(**batch).logits.float().softmax(-1)[:, self.entailment]
            best = max(best, float(probability.max()))
        return best

    def check(self, answer: Sequence[Sentence], passages: Sequence[str]) -> np.ndarray:
        """Support of every sentence by the passages it cites; 0 without a citation."""
        return np.array(
            [
                self.support(s.text, [passages[n - 1] for n in s.sources]) if s.sources else 0.0
                for s in answer
            ]
        )
