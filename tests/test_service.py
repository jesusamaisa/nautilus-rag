"""The service against a real PostgreSQL, with small stand-ins for the three models."""

import hashlib
import json
import os

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from nautilus import store
from nautilus.answer import NOT_FOUND
from nautilus.api import create_app
from nautilus.chunking import Chunk
from nautilus.config import settings
from nautilus.corpus import Paper
from nautilus.llm import LanguageModelError, Usage
from nautilus.service import Assistant, IndexMissing, Library, open_pool

pytestmark = pytest.mark.db
TEXTS = [
    ("a", "Side-scan sonar draws the sea floor with fan-shaped beams."),
    ("a", "Speckle noise makes sonar images hard to read."),
    ("b", "Killer whales are found by their calls in hydrophone recordings."),
    ("b", "Fin whale calls lie near 20 Hz."),
]


def vector(text):
    """Words hashed into a unit vector, so that shared words mean similar texts."""
    out = np.zeros(32, dtype=np.float32)
    for word in text.lower().strip("?.").split():
        out[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1
    return out / max(np.linalg.norm(out), 1e-9)


class FakeEmbedder:
    def queries(self, texts):
        return np.array([vector(t) for t in texts])


class FakeReranker:
    def scores(self, question, passages):
        words = set(question.lower().strip("?").split())
        return np.array([len(words & set(p.lower().split())) / 10 for p in passages])


class FakeModel:
    model = "fake"

    def __init__(self):
        self.prompts = []

    def stream(self, messages, limit=700):
        self.prompts.append(messages)
        question = messages[-1]["content"]
        if "broken" in question:
            raise LanguageModelError("no reply")
        reply = NOT_FOUND if "price" in question else "Beams are fan-shaped [1]. An extra claim."
        yield reply[:8], None
        yield reply[8:], Usage(50, 9)

    def chat(self, messages, limit=700):
        self.prompts.append(messages)
        if "Translate" in messages[0]["content"]:
            return "What draws the sea floor?", Usage()
        return "How does side-scan sonar work?\n", Usage()

    def available(self):
        return True


@pytest.fixture(scope="module")
def url():
    """A database of its own, so that a real index is never touched."""
    base = os.environ.get("NAUTILUS_DATABASE_URL", settings.database_url)
    name = "nautilus_test"
    with psycopg.connect(base, autocommit=True) as connection:
        connection.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        connection.execute(f"CREATE DATABASE {name}")
    yield base.rsplit("/", 1)[0] + f"/{name}"
    with psycopg.connect(base, autocommit=True) as connection:
        connection.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture(scope="module")
def pool(url):
    with open_pool(url) as pool:
        with pytest.raises(IndexMissing):
            Library(pool, FakeEmbedder(), FakeReranker())
        papers = [
            (Paper(i, f"Paper {i}", ["A. Author"], "2024-01-02", "sonar", "CC BY 4.0", "u", ""), 3)
            for i in "ab"
        ]
        chunks = [
            Chunk(d, i * 100, i * 100 + 50, t, i + 1, "1 X") for i, (d, t) in enumerate(TEXTS)
        ]
        with store.connect(url) as connection:
            vectors = np.array([vector(t) for _, t in TEXTS])
            store.write_index(connection, papers, chunks, vectors, {"embedding": "fake"})
        yield pool


@pytest.fixture
def assistant(pool):
    return Assistant(Library(pool, FakeEmbedder(), FakeReranker()), FakeModel())


@pytest.fixture
def client(assistant):
    app = create_app(assistant)
    # Entering the client would close the shared pool on exit, so the state is set by hand.
    app.state.assistant = assistant
    return TestClient(app)


def test_database_ranks_like_numpy(pool):
    vectors = np.array([vector(t) for _, t in TEXTS])
    query = vector("whale calls in recordings")
    with pool.connection() as connection:
        found = store.dense_search(connection, query, 4)
        only_a = store.dense_search(connection, query, 4, ["a"])
    assert found == list(np.argsort(-(vectors @ query), kind="stable"))
    assert set(only_a) == {0, 1}


def test_answer_with_sources(client):
    body = client.post("/api/v1/ask", json={"question": "What draws the sea floor?"}).json()
    assert body["answered"]
    assert body["text"] == "Beams are fan-shaped [1]. An extra claim."
    assert [s["sources"] for s in body["sentences"]] == [[1], []]
    assert body["passages"][0]["text"] == TEXTS[0][1]
    assert body["passages"][0]["url"] == "u#page=1"
    assert body["tokens"] == {"prompt_tokens": 50, "answer_tokens": 9}


def test_refusal_is_in_the_language_of_the_question(client):
    body = client.post("/api/v1/ask", json={"question": "Sonar price için ne kadar?"}).json()
    assert not body["answered"]
    assert body["text"].startswith("Bu koleksiyondaki")


def test_irrelevant_question_never_reaches_the_model(client, assistant, monkeypatch):
    monkeypatch.setattr(settings, "min_relevance", 0.05)
    body = client.post("/api/v1/ask", json={"question": "Unrelated topic entirely"}).json()
    assert not body["answered"]
    assert assistant.model.prompts == []


def test_stream_ends_with_the_checked_answer(client):
    text = client.post("/api/v1/ask/stream", json={"question": "What draws the sea floor?"}).text
    events = [block.split("\n") for block in text.strip().split("\n\n")]
    assert [e[0] for e in events] == ["event: piece", "event: piece", "event: answer"]
    assert json.loads(events[-1][1].removeprefix("data: "))["answered"]


def test_follow_up_is_rewritten_before_the_search(client):
    history = [{"question": "What is side-scan sonar?", "answer": "A sonar [1]."}]
    body = client.post(
        "/api/v1/ask", json={"question": "How does it work?", "history": history}
    ).json()
    assert body["question"] == "How does side-scan sonar work?"
    assert "prepare" in body["seconds"]


def test_turkish_question_is_searched_in_english(client, assistant):
    body = client.post("/api/v1/ask", json={"question": "Deniz tabanını ne çizer?"}).json()
    assert body["passages"][0]["text"] == TEXTS[0][1]
    # The model still sees the question as it was asked.
    assert assistant.model.prompts[-1][-1]["content"].endswith("Deniz tabanını ne çizer?")


def test_search_can_be_limited_to_a_paper(client):
    body = client.post("/api/v1/search", json={"question": "sonar whale", "papers": ["b"]}).json()
    assert {p["paper_id"] for p in body["passages"]} == {"b"}
    unknown = client.post("/api/v1/search", json={"question": "sonar", "papers": ["zzz"]})
    assert unknown.status_code == 404


def test_model_failure_is_reported(client):
    assert client.post("/api/v1/ask", json={"question": "broken sonar"}).status_code == 503
    text = client.post("/api/v1/ask/stream", json={"question": "broken sonar"}).text
    assert text.startswith("event: error")


def test_feedback_and_log(client, pool):
    body = client.post("/api/v1/ask", json={"question": "What draws the sea floor?"}).json()
    path = f"/api/v1/questions/{body['id']}/feedback"
    assert client.post(path, json={"helpful": True}).status_code == 204
    with pool.connection() as connection:
        row = connection.execute("SELECT * FROM questions WHERE id = %s", [body["id"]]).fetchone()
    assert row["helpful"] and row["sources"][0]["paper_id"] == "a"
    assert (
        client.post("/api/v1/questions/999999/feedback", json={"helpful": True}).status_code == 404
    )


def test_report_keeps_the_numbers_of_the_video_analysis(client):
    video = {"counts": {"fish": 12, "small_fish": 3}, "frame_count": 300, "fps": 15, "tracks": []}
    body = client.post("/api/v1/reports", json=video).json()
    assert body["observation"] == (
        "15 animals were counted in 20 seconds of video: 12 fish, 3 small fish."
    )
    assert len(body["sections"]) == 3


def test_metrics_health_and_page(client):
    client.post("/api/v1/ask", json={"question": "What draws the sea floor?"})
    metrics = client.get("/metrics").text
    assert 'nautilus_questions_total{language="en",outcome="answered"} 1.0' in metrics
    assert "nautilus_uncited_sentences_total 1.0" in metrics
    assert client.get("/api/v1/health").json()["passages"] == len(TEXTS)
    assert "<title>Nautilus</title>" in client.get("/").text
    assert client.post("/api/v1/ask", json={"question": "x"}).status_code == 422
