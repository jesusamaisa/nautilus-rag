"""The paper collection: a manifest in the repository, PDFs downloaded from arXiv."""

import hashlib
import json
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from nautilus.config import MANIFEST, settings

PAUSE = 3.0  # seconds between requests, as the arXiv API terms ask


@dataclass(frozen=True)
class Paper:
    """One entry of ``corpus/documents.json``."""

    id: str
    title: str
    authors: list[str]
    published: str
    topic: str
    license: str
    url: str
    sha256: str

    @property
    def path(self) -> Path:
        """Location of the PDF on this machine."""
        return settings.pdf_dir / f"{self.id}.pdf"


def load_manifest(path: Path = MANIFEST) -> list[Paper]:
    """Read the paper list."""
    return [Paper(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


def fetch(paper: Paper, retries: int = 4) -> bytes:
    """Download one PDF."""
    request = urllib.request.Request(
        f"https://export.arxiv.org/pdf/{paper.id}", headers={"User-Agent": "nautilus-rag/0.1"}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if data.startswith(b"%PDF"):
                return data
        except OSError:
            if attempt == retries - 1:
                raise
        time.sleep(PAUSE * 2 ** (attempt + 1))
    raise OSError(f"{paper.id}: the server did not return a PDF")


def download(papers: list[Paper]) -> Iterator[tuple[Paper, str]]:
    """Fetch missing PDFs one after another and report what happened to each."""
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    for paper in papers:
        if paper.path.exists():
            yield paper, "present"
            continue
        data = fetch(paper)
        partial = paper.path.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(paper.path)
        same = hashlib.sha256(data).hexdigest() == paper.sha256
        # arXiv rebuilds PDFs now and then, so a new hash is worth a note but is not an error.
        yield paper, "downloaded" if same else "downloaded, file differs from the recorded one"
        time.sleep(PAUSE)
