"""Small client for a local Ollama server."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx

from nautilus.config import settings


class LanguageModelError(RuntimeError):
    """The language model cannot be reached or refused the request."""


@dataclass(frozen=True)
class Usage:
    """What one reply cost."""

    prompt_tokens: int = 0
    answer_tokens: int = 0


class Ollama:
    """Chat with one local model."""

    def __init__(self, model: str = "", url: str = "", timeout: float = 180) -> None:
        """Remember where the server is; nothing is contacted yet."""
        self.model = model or settings.llm
        self.client = httpx.Client(base_url=url or settings.ollama_url, timeout=timeout)

    def _body(self, messages: list[dict[str, str]], limit: int, **extra: Any) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": messages,
            "think": False,
            "keep_alive": "10m",
            # Temperature 0 and a fixed seed: the same question should give the same answer.
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": limit},
            **extra,
        }

    def stream(
        self, messages: list[dict[str, str]], limit: int = 700
    ) -> Iterator[tuple[str, Usage | None]]:
        """Yield pieces of the reply; the last item carries the token counts."""
        try:
            body = self._body(messages, limit, stream=True)
            with self.client.stream("POST", "/api/chat", json=body) as response:
                if response.status_code != 200:
                    raise LanguageModelError(response.read().decode(errors="replace")[:300])
                for line in response.iter_lines():
                    row = json.loads(line)
                    if "error" in row:
                        raise LanguageModelError(row["error"])
                    usage = None
                    if row.get("done"):
                        usage = Usage(row.get("prompt_eval_count", 0), row.get("eval_count", 0))
                    yield row.get("message", {}).get("content", ""), usage
        except httpx.HTTPError as error:
            raise LanguageModelError(f"no reply from Ollama: {error}") from error

    def chat(self, messages: list[dict[str, str]], limit: int = 700) -> tuple[str, Usage]:
        """Return the whole reply."""
        parts, usage = [], Usage()
        for text, final in self.stream(messages, limit):
            parts.append(text)
            usage = final or usage
        return "".join(parts), usage

    def available(self) -> bool:
        """Whether the server runs and has the model."""
        try:
            tags = self.client.get("/api/tags", timeout=3).json()["models"]
        except (httpx.HTTPError, ValueError, KeyError):
            return False
        return self.model in {t["name"] for t in tags}
