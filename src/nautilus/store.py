"""PostgreSQL with pgvector: papers, passages, their vectors and the question log."""

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from nautilus.chunking import Chunk
from nautilus.config import settings
from nautilus.corpus import Paper

SCHEMA = """
DROP TABLE IF EXISTS chunks, papers, index_info;
CREATE TABLE papers (
    id text PRIMARY KEY, title text NOT NULL, authors text[] NOT NULL, published date NOT NULL,
    topic text NOT NULL, license text NOT NULL, url text NOT NULL, pages int NOT NULL
);
CREATE TABLE chunks (
    id int PRIMARY KEY, paper_id text NOT NULL REFERENCES papers, page int NOT NULL,
    section text NOT NULL, char_start int NOT NULL, char_end int NOT NULL, text text NOT NULL,
    embedding vector({dimensions}) NOT NULL
);
CREATE INDEX ON chunks (paper_id);
CREATE TABLE index_info (settings jsonb NOT NULL, built_at timestamptz NOT NULL DEFAULT now());
"""
LOG = """
CREATE TABLE IF NOT EXISTS questions (
    id bigserial PRIMARY KEY, asked_at timestamptz NOT NULL DEFAULT now(), question text NOT NULL,
    language text NOT NULL, answered boolean NOT NULL, answer text NOT NULL, sources jsonb NOT NULL,
    seconds jsonb NOT NULL, prompt_tokens int NOT NULL, answer_tokens int NOT NULL,
    helpful boolean
);
"""


def connect(url: str = "", **options: Any) -> psycopg.Connection:
    """Open a connection."""
    return psycopg.connect(url or settings.database_url, row_factory=dict_row, **options)


def write_index(
    connection: psycopg.Connection,
    papers: Sequence[tuple[Paper, int]],
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    info: dict[str, Any],
) -> None:
    """Replace the whole index in one transaction, so readers never see half of it."""
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(connection)  # before the cursor exists, because a cursor copies the types
    with connection.transaction(), connection.cursor() as cursor:
        cursor.execute(SCHEMA.format(dimensions=vectors.shape[1]))
        cursor.executemany(
            "INSERT INTO papers VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (p.id, p.title, p.authors, p.published, p.topic, p.license, p.url, pages)
                for p, pages in papers
            ],
        )
        with cursor.copy("COPY chunks FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "text", "int4", "text", "int4", "int4", "text", "vector"])
            for i, (c, vector) in enumerate(zip(chunks, vectors, strict=True)):
                copy.write_row((i, c.doc, c.page, c.section, c.start, c.end, c.text, vector))
        cursor.execute("INSERT INTO index_info (settings) VALUES (%s)", [json.dumps(info)])


def dense_search(
    connection: psycopg.Connection, vector: np.ndarray, k: int, papers: Sequence[str] | None = None
) -> list[int]:
    """Nearest passages by cosine distance.

    This is an exact scan on purpose: with a few thousand passages it takes milliseconds, and an
    approximate index would only add a way to miss results.
    """
    rows = connection.execute(
        """
        SELECT id FROM chunks
        WHERE %(papers)s::text[] IS NULL OR paper_id = ANY(%(papers)s)
        ORDER BY embedding <=> %(vector)s, id LIMIT %(k)s
        """,
        {"papers": list(papers) if papers else None, "vector": vector, "k": k},
    )
    return [row["id"] for row in rows]


def log_question(connection: psycopg.Connection, row: dict[str, Any]) -> int:
    """Store one answered question and return its id."""
    result = connection.execute(
        """
        INSERT INTO questions
            (question, language, answered, answer, sources, seconds, prompt_tokens, answer_tokens)
        VALUES (%(question)s, %(language)s, %(answered)s, %(answer)s, %(sources)s, %(seconds)s,
                %(prompt_tokens)s, %(answer_tokens)s)
        RETURNING id
        """,
        {**row, "sources": json.dumps(row["sources"]), "seconds": json.dumps(row["seconds"])},
    )
    return result.fetchone()["id"]  # type: ignore[index]
