"""Command line."""

import time
from dataclasses import asdict
from typing import Annotated

import typer

from nautilus.config import settings

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def download() -> None:
    """Fetch the papers of the collection from arXiv."""
    from nautilus import corpus

    for paper, state in corpus.download(corpus.load_manifest()):
        typer.echo(f"{paper.id:14} {state}")


@app.command()
def index() -> None:
    """Cut, embed and store the papers."""
    from nautilus import store
    from nautilus.corpus import load_manifest
    from nautilus.pipeline import cached_vectors, cut_corpus, embedder, load_documents, passage_text

    start = time.perf_counter()
    papers = {p.id: p for p in load_manifest()}
    documents = load_documents()
    for document in documents.values():
        if document.empty_pages:
            typer.echo(f"{document.id}: no text on pages {document.empty_pages}")
    name = settings.embedding
    chunks = cut_corpus(settings.chunk_method, settings.chunk_size, settings.chunk_overlap, name)
    typer.echo(f"{len(chunks)} passages, computing vectors with {name}")
    texts = [passage_text(papers[c.doc], c) for c in chunks]
    vectors = cached_vectors(name, texts, lambda t: embedder(name).passages(t))
    info = {
        "embedding": name,
        "method": settings.chunk_method,
        "size": settings.chunk_size,
        "overlap": settings.chunk_overlap,
    }
    with store.connect() as connection:
        pages = [(papers[i], len(d.page_starts)) for i, d in documents.items()]
        store.write_index(connection, pages, chunks, vectors, info)
    typer.echo(f"Stored in {time.perf_counter() - start:.0f} s")


@app.command()
def ask(
    question: str,
    language: Annotated[str, typer.Option(help="en or tr; detected when empty")] = "",
) -> None:
    """Answer one question in the terminal."""
    from nautilus.service import Assistant, Library, open_pool

    with open_pool() as pool:
        answer = Assistant(Library(pool)).ask(question, language=language)
    typer.echo(answer.text)
    for i, passage in enumerate(answer.passages, 1):
        typer.echo(f"  [{i}] {passage.title}, page {passage.page}")
    typer.echo(f"  {answer.seconds} {asdict(answer.usage)}")


@app.command()
def evaluate(
    step: Annotated[
        str, typer.Argument(help="chunking, options, search, latency, answers, sample or agreement")
    ],
) -> None:
    """Repeat one of the experiments and write its report to reports/."""
    from nautilus import evaluation, experiments, generation
    from nautilus.service import Assistant, Library, open_pool

    human_check = evaluation.QUESTIONS.parent / "human_check.csv"
    setup = (settings.chunk_method, settings.chunk_size, settings.chunk_overlap)
    if step == "chunking":
        experiments.chunking_report()
    elif step == "options":
        experiments.options_report(setup, settings.embedding)
    elif step == "search":
        experiments.search_report(setup, ("bge-m3", "e5-base", "e5-small"), settings.embedding)
    elif step in ("latency", "answers"):
        with open_pool() as pool:
            assistant = Assistant(Library(pool))
            if step == "latency":
                experiments.latency_report(assistant.library)
                return
            generation.run(assistant)
            del assistant  # frees the graphics card for the model that checks the answers
        generation.report()
    elif step == "sample":
        if human_check.exists():
            raise typer.BadParameter(f"{human_check} exists; delete it to draw a new sample")
        generation.export_sample(human_check)
    elif step == "agreement":
        for name, value in generation.agreement(human_check).items():
            typer.echo(f"{name}: {value}")
    else:
        raise typer.BadParameter("unknown step")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the API and the web page."""
    import uvicorn

    uvicorn.run("nautilus.api:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    app()
