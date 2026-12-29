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

    @property
    def pdf_dir(self) -> Path:
        """Folder of the downloaded papers."""
        return self.data_dir / "pdf"

    @property
    def cache_dir(self) -> Path:
        """Folder of cached document embeddings used by the experiments."""
        return self.data_dir / "cache"


settings = Settings()
