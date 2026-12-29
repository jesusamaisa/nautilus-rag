"""Paths and settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "corpus" / "documents.json"
QUESTIONS = ROOT / "evaluation" / "questions.jsonl"
REPORTS = ROOT / "reports"


class Settings(BaseSettings):
    """Everything that differs between machines; override with ``NAUTILUS_*`` variables."""

    model_config = SettingsConfigDict(env_prefix="NAUTILUS_", env_file=".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    database_url: str = "postgresql://nautilus:nautilus@127.0.0.1:5434/nautilus"
    ollama_url: str = "http://127.0.0.1:11434"
    llm: str = "qwen3.5:4b"
    device: str = "auto"
    # Search settings. The values come from the experiments in reports/.
    embedding: str = "e5-base"
    chunk_method: str = "recursive"
    chunk_size: int = 256
    chunk_overlap: int = 32
    depth: int = 50  # passages taken from each search
    keyword_weight: float = 1.0
    translate: bool = True  # search with an English version of questions in other languages
    rerank: bool = True
    reranked: int = 30  # passages the cross-encoder reads
    passages: int = 8  # passages the language model gets
    min_relevance: float = 0.002  # below this the language model is not even asked

    @property
    def pdf_dir(self) -> Path:
        """Folder of the downloaded papers."""
        return self.data_dir / "pdf"

    @property
    def cache_dir(self) -> Path:
        """Folder of cached document embeddings used by the experiments."""
        return self.data_dir / "cache"


settings = Settings()
