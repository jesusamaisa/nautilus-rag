"""HTTP interface."""

import json
import math
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from nautilus import report
from nautilus.answer import Passage, detect_language
from nautilus.llm import LanguageModelError
from nautilus.service import Answer, Assistant, Library, open_pool

Language = Literal["en", "tr"]
Question = Annotated[str, Field(min_length=3, max_length=500)]
PaperIds = Annotated[list[str], Field(max_length=20)]


class SearchRequest(BaseModel):
    """Find passages without writing an answer."""

    question: Question
    k: Annotated[int, Field(ge=1, le=20)] = 5
    papers: PaperIds | None = None


class Turn(BaseModel):
    """An earlier question of the conversation."""

    question: Annotated[str, Field(max_length=500)]
    answer: Annotated[str, Field(max_length=4000)]


class AskRequest(BaseModel):
    """Ask for a cited answer."""

    question: Question
    language: Language | None = None
    papers: PaperIds | None = None
    history: Annotated[list[Turn], Field(max_length=10)] = []


class Feedback(BaseModel):
    """Whether an answer helped."""

    helpful: bool


class VideoResult(BaseModel):
    """The fields of an AquaVision job result that the report needs; others are ignored."""

    counts: dict[Annotated[str, Field(max_length=40)], Annotated[int, Field(ge=0)]]
    frame_count: Annotated[int, Field(ge=1)]
    fps: Annotated[float, Field(gt=0)]
    language: Language = "en"


class Metrics:
    """Prometheus metrics of one application."""

    def __init__(self) -> None:
        """Create the collectors in their own registry."""
        self.registry = CollectorRegistry()
        self.questions = Counter(
            "nautilus_questions_total",
            "Questions by language and outcome",
            ["language", "outcome"],
            registry=self.registry,
        )
        self.seconds = Histogram(
            "nautilus_step_seconds",
            "Duration of each step of an answer",
            ["step"],
            buckets=(0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100),
            registry=self.registry,
        )
        self.relevance = Histogram(
            "nautilus_best_relevance",
            "Reranker score of the best passage; a falling value means questions off topic",
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99),
            registry=self.registry,
        )
        self.tokens = Counter(
            "nautilus_tokens_total", "Language model tokens", ["kind"], registry=self.registry
        )
        self.uncited = Counter(
            "nautilus_uncited_sentences_total",
            "Sentences the model wrote without a source",
            registry=self.registry,
        )

    def record(self, answer: Answer) -> None:
        """Count one answer."""
        outcome = "answered" if answer.answered else "refused"
        self.questions.labels(answer.language, outcome).inc()
        for step, value in answer.seconds.items():
            self.seconds.labels(step).observe(value)
        if answer.passages and not math.isnan(answer.passages[0].relevance):
            self.relevance.observe(answer.passages[0].relevance)
        self.tokens.labels("prompt").inc(answer.usage.prompt_tokens)
        self.tokens.labels("answer").inc(answer.usage.answer_tokens)
        if answer.answered:
            self.uncited.inc(sum(not s.sources for s in answer.sentences))


def passage_json(passage: Passage, url: str) -> dict[str, Any]:
    """A passage with a link that opens the paper at the right page."""
    row = asdict(passage)
    row["relevance"] = None if math.isnan(passage.relevance) else round(passage.relevance, 4)
    row["url"] = f"{url}#page={passage.page}"
    return row


def create_app(assistant: Assistant | None = None) -> FastAPI:
    """Build the application; tests pass their own assistant."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.assistant = assistant or Assistant(Library(open_pool()))
        yield
        app.state.assistant.library.pool.close()

    app = FastAPI(title="Nautilus RAG", version="0.1.0", lifespan=lifespan)
    metrics = Metrics()

    def current(request: Request) -> Assistant:
        return request.app.state.assistant

    Current = Annotated[Assistant, Depends(current)]

    def answer_json(helper: Assistant, answer: Answer) -> dict[str, Any]:
        papers = helper.library.papers
        return {
            "id": answer.log_id,
            "question": answer.question,
            "language": answer.language,
            "answered": answer.answered,
            "text": answer.text,
            "sentences": [asdict(s) for s in answer.sentences],
            "passages": [passage_json(p, papers[p.paper_id]["url"]) for p in answer.passages],
            "seconds": answer.seconds,
            "tokens": asdict(answer.usage),
        }

    def check_papers(helper: Assistant, ids: list[str] | None) -> None:
        unknown = set(ids or ()) - set(helper.library.papers)
        if unknown:
            raise HTTPException(404, f"unknown papers: {', '.join(sorted(unknown))}")

    def finish(helper: Assistant, answer: Answer) -> dict[str, Any]:
        helper.log(answer)
        metrics.record(answer)
        return answer_json(helper, answer)

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/metrics", include_in_schema=False)
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/v1/health")
    def health(helper: Current) -> dict[str, Any]:
        """Whether search and language model are ready."""
        return {
            "status": "ok",
            "passages": len(helper.library.rows),
            "index": helper.library.info,
            "language_model": helper.model.model,
            "language_model_ready": helper.model.available(),
        }

    @app.get("/api/v1/papers")
    def papers(helper: Current) -> list[dict[str, Any]]:
        """The collection with licences and links."""
        return list(helper.library.papers.values())

    @app.post("/api/v1/search")
    def search(body: SearchRequest, helper: Current) -> dict[str, Any]:
        """Best passages for a question."""
        check_papers(helper, body.papers)
        found, seconds = helper.library.search(body.question, body.k, body.papers)
        links = helper.library.papers
        return {
            "passages": [passage_json(p, links[p.paper_id]["url"]) for p in found],
            "seconds": {k: round(v, 4) for k, v in seconds.items()},
        }

    def options(body: AskRequest) -> dict[str, Any]:
        return {
            "language": body.language or detect_language(body.question),
            "papers": body.papers,
            "history": [(t.question, t.answer) for t in body.history],
        }

    @app.post("/api/v1/ask")
    def ask(body: AskRequest, helper: Current) -> dict[str, Any]:
        """Cited answer in one piece."""
        check_papers(helper, body.papers)
        try:
            answer = helper.ask(body.question, **options(body))
        except LanguageModelError as error:
            raise HTTPException(503, str(error)) from error
        return finish(helper, answer)

    @app.post("/api/v1/ask/stream")
    def ask_stream(body: AskRequest, helper: Current) -> StreamingResponse:
        """Cited answer as server-sent events: ``piece`` while writing, then ``answer``."""
        check_papers(helper, body.papers)

        def events() -> Iterator[str]:
            try:
                for item in helper.stream(body.question, **options(body)):
                    if isinstance(item, str):
                        yield event("piece", item)
                    else:
                        yield event("answer", finish(helper, item))
            except LanguageModelError as error:
                yield event("error", str(error))

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/v1/questions/{question_id}/feedback", status_code=204)
    def feedback(question_id: int, body: Feedback, helper: Current) -> None:
        """Remember whether an answer helped."""
        with helper.library.pool.connection() as connection:
            changed = connection.execute(
                "UPDATE questions SET helpful = %s WHERE id = %s", (body.helpful, question_id)
            ).rowcount
        if not changed:
            raise HTTPException(404, "unknown question")

    @app.post("/api/v1/reports")
    def reports(body: VideoResult, helper: Current) -> dict[str, Any]:
        """Report on an AquaVision video result, with literature on how to read the counts."""
        start = time.perf_counter()
        try:
            summary, sections = report.write(
                helper, body.counts, body.frame_count / body.fps, body.language
            )
        except LanguageModelError as error:
            raise HTTPException(503, str(error)) from error
        return {
            "observation": summary,
            "sections": [
                {"title": s.title, "answer": answer_json(helper, s.answer)} for s in sections
            ],
            "seconds": round(time.perf_counter() - start, 2),
        }

    return app


def event(name: str, data: Any) -> str:
    """One server-sent event; JSON keeps line breaks inside the data."""
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
