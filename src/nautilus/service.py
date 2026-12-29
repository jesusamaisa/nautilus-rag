"""The running system: search the index, write a cited answer, keep a log."""

import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from nautilus import store
from nautilus.answer import (
    FOLLOW_UP,
    REFUSAL,
    TRANSLATE,
    Passage,
    Sentence,
    build_messages,
    detect_language,
    first_line,
    is_refusal,
    split_reply,
)
from nautilus.bm25 import BM25
from nautilus.config import settings
from nautilus.fusion import reciprocal_rank_fusion, top
from nautilus.llm import Ollama, Usage
from nautilus.models import Embedder, Reranker


class IndexMissing(RuntimeError):
    """The database has no index yet."""


@dataclass
class Answer:
    """Everything the reader needs to check a reply."""

    question: str
    language: str
    answered: bool
    sentences: list[Sentence]
    passages: list[Passage]
    seconds: dict[str, float]
    usage: Usage = field(default_factory=Usage)
    log_id: int | None = None

    @property
    def text(self) -> str:
        """Plain text with citation numbers."""
        return " ".join(
            s.text[:-1] + "".join(f" [{n}]" for n in s.sources) + s.text[-1]
            if s.sources and s.text[-1] in ".!?"
            else s.text + "".join(f" [{n}]" for n in s.sources)
            for s in self.sentences
        )


class Library:
    """Search over the stored papers."""

    def __init__(
        self,
        pool: ConnectionPool,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        """Read the passages for the keyword index and load the models the index was built with."""
        self.pool = pool
        with pool.connection() as connection:
            try:
                info = connection.execute("SELECT settings FROM index_info").fetchone()
            except psycopg.errors.UndefinedTable:
                info = None
            if info is None:
                raise IndexMissing("the database holds no index; run `nautilus index` first")
            self.info: dict[str, Any] = info["settings"]
            self.papers = {
                r["id"]: r for r in connection.execute("SELECT * FROM papers ORDER BY topic, title")
            }
            self.rows = connection.execute(
                "SELECT id, paper_id, page, section, text FROM chunks ORDER BY id"
            ).fetchall()
        self.texts = [
            f"{self.papers[r['paper_id']]['title']}. {r['section']}\n{r['text']}" for r in self.rows
        ]
        self.owner = np.array([r["paper_id"] for r in self.rows])
        self.bm25 = BM25(self.texts)
        self.embedder = embedder or Embedder(self.info["embedding"])
        self.reranker = reranker or (Reranker() if settings.rerank else None)
        self.lock = threading.Lock()  # one model call at a time on the device

    def search(
        self, question: str, k: int = 0, papers: Sequence[str] | None = None
    ) -> tuple[list[Passage], dict[str, float]]:
        """Best passages for a question, and how long each step took."""
        k = k or settings.passages
        clock = time.perf_counter
        start = clock()
        with self.lock:
            vector = self.embedder.queries([question])[0]
        embedded = clock()
        with self.pool.connection() as connection:
            meaning = store.dense_search(connection, vector, settings.depth, papers)
        words = self.bm25.scores(question)
        if papers:
            words = np.where(np.isin(self.owner, list(papers)), words, 0.0)
        rows = reciprocal_rank_fusion(
            [meaning, top(words, settings.depth, 0.0)], weights=[1.0, settings.keyword_weight]
        )[: settings.reranked]
        searched = clock()
        if self.reranker:
            with self.lock:
                scores = self.reranker.scores(question, [self.texts[r] for r in rows])
            order = top(scores, k)
            found = [(rows[i], float(scores[i])) for i in order]
        else:
            found = [(r, float("nan")) for r in rows[:k]]
        seconds = {
            "embed": embedded - start,
            "search": searched - embedded,
            "rerank": clock() - searched,
        }
        return [self._passage(r, s) for r, s in found], seconds

    def _passage(self, row: int, relevance: float) -> Passage:
        r = self.rows[row]
        title = self.papers[r["paper_id"]]["title"]
        return Passage(row, r["paper_id"], title, r["page"], r["section"], r["text"], relevance)


class Assistant:
    """Question in, cited answer out."""

    def __init__(self, library: Library, model: Ollama | None = None) -> None:
        """Combine search and language model."""
        self.library = library
        self.model = model or Ollama()

    def standalone(self, question: str, history: Sequence[tuple[str, str]]) -> str:
        """Resolve words such as "it" with the earlier turns, so that the search can work."""
        if not history:
            return question
        talk = "\n".join(f"Question: {q}\nAnswer: {a[:600]}" for q, a in history[-3:])
        reply, _ = self.model.chat(
            [
                {"role": "system", "content": FOLLOW_UP},
                {"role": "user", "content": f"{talk}\nLast question: {question}"},
            ],
            limit=120,
        )
        return first_line(reply) or question

    def translate(self, question: str) -> str:
        """English version of a question, because the papers are in English."""
        reply, _ = self.model.chat(
            [{"role": "system", "content": TRANSLATE}, {"role": "user", "content": question}],
            limit=120,
        )
        return first_line(reply) or question

    def stream(
        self,
        question: str,
        language: str = "",
        papers: Sequence[str] | None = None,
        history: Sequence[tuple[str, str]] = (),
    ) -> Iterator[str | Answer]:
        """Yield the reply piece by piece and finish with the complete answer."""
        start = time.perf_counter()
        language = language or detect_language(question)
        full = self.standalone(question, history)
        query = self.translate(full) if language != "en" and settings.translate else full
        prepared = time.perf_counter()
        passages, seconds = self.library.search(query, papers=papers)
        if query != question:
            seconds = {"prepare": prepared - start, **seconds}
        parts: list[str] = []
        usage = Usage()
        relevant = not self.library.reranker or (
            bool(passages) and passages[0].relevance >= settings.min_relevance
        )
        writing = time.perf_counter()
        if relevant:
            for piece, final in self.model.stream(build_messages(full, passages, language)):
                parts.append(piece)
                usage = final or usage
                if piece:
                    yield piece
        reply = "".join(parts)
        seconds["write"] = time.perf_counter() - writing
        seconds["total"] = time.perf_counter() - start
        sentences = split_reply(reply, len(passages))
        answered = relevant and not is_refusal(reply) and bool(sentences)
        if not answered:
            sentences = [Sentence(REFUSAL[language], ())]
        seconds = {key: round(value, 3) for key, value in seconds.items()}
        yield Answer(full, language, answered, sentences, passages, seconds, usage)

    def ask(self, question: str, **options: Any) -> Answer:
        """Complete answer in one piece."""
        *_, answer = self.stream(question, **options)
        assert isinstance(answer, Answer)
        return answer

    def log(self, answer: Answer) -> int:
        """Keep question and answer for monitoring."""
        with self.library.pool.connection() as connection:
            answer.log_id = store.log_question(
                connection,
                {
                    "question": answer.question,
                    "language": answer.language,
                    "answered": answer.answered,
                    "answer": answer.text,
                    "sources": [
                        {
                            k: v
                            for k, v in asdict(p).items()
                            if k in ("paper_id", "page", "chunk_id")
                        }
                        for p in answer.passages
                    ],
                    "seconds": answer.seconds,
                    "prompt_tokens": answer.usage.prompt_tokens,
                    "answer_tokens": answer.usage.answer_tokens,
                },
            )
        return answer.log_id


def open_pool(url: str = "") -> ConnectionPool:
    """Connections that know the vector type; the question log is created when missing."""

    def configure(connection: psycopg.Connection) -> None:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.commit()
        register_vector(connection)

    pool = ConnectionPool(
        url or settings.database_url,
        min_size=1,
        max_size=5,
        kwargs={"row_factory": store.dict_row},
        configure=configure,
        open=True,
        timeout=15,
    )
    with pool.connection() as connection:
        connection.execute(store.LOG)
    return pool
