# Nautilus RAG

**Ask 52 open-access papers on ships, underwater robots, whales, reefs and sonar. The answer cites the paper and page
sentence by sentence, and marks a sentence that has no source.**

![Python](https://img.shields.io/badge/python-3.12-blue) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791) ![FastAPI](https://img.shields.io/badge/FastAPI-service-009688) ![Models](https://img.shields.io/badge/models-local%20only-5b6b73) ![License](https://img.shields.io/badge/license-MIT-green)

Questions can be asked in English or Turkish; the papers are in English. Retrieval is written by hand and measured
step by step on 130 questions whose evidence is an exact quote from a paper. Everything runs on one laptop: no API
key, no cost per question.

![A question with its cited answer and the passages it came from](docs/screenshot.jpg)

**Contents:** [What it does](#what-it-does) · [Results](#results) · [How it works](#how-it-works) ·
[Running it](#running-it) · [API](#api) · [The collection](#the-collection) · [The question set](#the-question-set) ·
[Experiments](#experiments) · [Checking the answers](#checking-the-answers) · [Project layout](#project-layout) ·
[Design decisions](#design-decisions) · [Limits](#limits) · [Tests](#tests)

## What it does

A general chat model answers a question about ship noise or underwater robots from memory, and nobody can tell where a
sentence comes from. Nautilus first looks the question up in real papers and then writes from what it found:

- **Cited answers.** Every sentence ends with the number of its source. The link opens the paper on the right page.
- **No answer is an answer.** If the papers do not cover a question, it says so instead of inventing something.
- **Two languages.** A Turkish question is searched in English and answered in Turkish.
- **Conversations.** "And how deep can it dive?" is understood together with the question before it.
- **Reports.** The animal counts of [AquaVision](https://github.com/jesusamaisa/aquavision-ai), a project that counts
  animals in underwater video, become a short observation with literature on how far such counts can be trusted.

## Results

Measured on the 87 test questions, which were not used for any choice. 76 of them have an answer in the papers.

| | English question | Turkish question |
|---|---:|---:|
| Right paper among the first five passages | 0.98 | 0.94 |
| Needed facts in the first five passages (Recall@5) | 0.78 <br/><sub>0.69 to 0.86</sub> | 0.70 <br/><sub>0.60 to 0.79</sub> |
| Needed facts in the eight passages the model reads | 0.84 | 0.77 |
| MRR / nDCG@10 | 0.69 / 0.72 | 0.64 / 0.66 |
| **Answers graded as correct** | **69 of 76** | **56 of 76** |
| partly correct / wrong / refused | 6 / 1 / 0 | 13 / 6 / 1 |
| Nothing invented when the papers have no answer | 11 of 11 | 11 of 11 |
| Sentences with a source | 99% | 97% |
| Needed facts whose passage is cited | 75% | 71% |
| Sentences not backed by their source (estimate, both languages) | about 11% <br/><sub>5 to 19%</sub> | |
| Median time for an answer (RTX 4050 laptop) | 2.3 s | 3.1 s |
| Tokens read / written per answer | 2,050 / 59 | 2,066 / 78 |

Small print: 95% bootstrap intervals. The answers were **graded automatically** against the reference answer and the
quotes; no person has confirmed the grades yet. They are in [`evaluation/grades.jsonl`](evaluation/grades.jsonl), so
they can be disputed one by one.

Three things I did not expect:

1. **Translating the question beats a multilingual model.** Searching English papers directly with a Turkish question
   finds 0.48 of the facts, with a translated question 0.70.
2. **Recall@5 picks the wrong passage size.** It favours 1024 tokens; for the same amount of text given to the model,
   256 is far better.
3. **The check for unsupported sentences is wrong in most of its complaints.** See
   [Checking the answers](#checking-the-answers).

![Recall at five for each search step](reports/figures/search.png)

## How it works

```mermaid
flowchart LR
    P[52 PDFs] --> T[Text with page numbers<br/>no headers, no reference lists]
    T --> C[Passages]
    C --> DB[(PostgreSQL<br/>pgvector)]
    Q[Question] -->|Turkish| TR[Translate] --> S
    Q -->|English| S
    S[BM25 + dense search] --> F[Rank fusion] --> R[Cross-encoder<br/>reads 30, keeps 8]
    DB --> S
    R --> L[Qwen3.5 4B<br/>via Ollama] --> A[Answer, one source<br/>per sentence]
    R -->|nothing relevant| N["Not in these papers"]
```

1. **Reading the papers** ([`parsing.py`](src/nautilus/parsing.py)). Every character keeps its page. Page headers, line
   breaks inside words and reference lists are removed: a list of titles looks relevant to any question and answers none.
2. **Cutting** ([`chunking.py`](src/nautilus/chunking.py)). Passages of 256 tokens that end at a sentence, with a small
   overlap. Title and section are put in front before searching, because "the vehicle" alone means nothing.
3. **Searching** ([`bm25.py`](src/nautilus/bm25.py), [`store.py`](src/nautilus/store.py)). Word search finds names,
   vector search finds meaning. [Rank fusion](src/nautilus/fusion.py) joins both by position, since their scores cannot
   be compared.
4. **Reranking.** A cross-encoder reads question and passage together. It is slow and precise, so it only sees the best 30.
5. **Answering** ([`answer.py`](src/nautilus/answer.py)). The model gets eight numbered passages and six rules. The
   reply is cut into sentences, and sources that do not exist are dropped.
6. **Refusing.** If even the best passage is irrelevant, the language model is not asked at all.

| Part | Choice | Why |
|---|---|---|
| Text | [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) | Permissive licence; no scanned pages in the collection, so no OCR. Pages without text are reported |
| Passages | 256 tokens, 32 overlap | Best use of the model's limited reading space, see [Experiments](#experiments) |
| Search | BM25 + multilingual-e5-base, joined by reciprocal rank fusion | Names such as COMCORE need words, paraphrases need meaning |
| Reranking | bge-reranker-v2-m3 | The largest single gain |
| Storage | PostgreSQL with pgvector, exact scan | 2,797 passages are scanned in milliseconds; an approximate index would only add errors |
| Language model | Qwen3.5 4B, 4-bit | Fits on a 6 GB laptop card together with the search models |

## Running it

You need [uv](https://docs.astral.sh/uv/), Docker and [Ollama](https://ollama.com). A graphics card helps but is not required.

```bash
ollama pull qwen3.5:4b
docker compose up -d db
uv sync
uv run nautilus download   # the papers, from arXiv, about three minutes
uv run nautilus index      # downloads the embedding model (1.1 GB) on the first run
uv run nautilus serve      # http://127.0.0.1:8000, downloads the reranker (2.3 GB) on the first run
```

Or ask in the terminal:

```bash
uv run nautilus ask "Why does ship noise travel further in shallow water?"
```

Without Python on the machine, only Docker and Ollama (the container searches on the processor, which is slow):

```bash
docker compose build
docker compose run --rm api nautilus download
docker compose run --rm api nautilus index
docker compose up -d       # http://127.0.0.1:8000
```

On Linux, Ollama must also listen on the Docker network: start it with `OLLAMA_HOST=0.0.0.0`.

**Speed.** With an RTX 4050 laptop card, a search takes about 0.35 seconds. On the laptop's processor alone it takes
about 26, nearly all of it in the cross-encoder. `NAUTILUS_RERANKED=10` cuts that to 9 seconds and costs 0.06 Recall@5
on the dev questions (0.75 instead of 0.81), so the container uses this setting.

Settings are environment variables or lines in a `.env` file ([example](.env.example)):

| Variable | Default | |
|---|---|---|
| `NAUTILUS_DATABASE_URL` | local container | PostgreSQL with pgvector |
| `NAUTILUS_OLLAMA_URL`, `NAUTILUS_LLM` | `http://127.0.0.1:11434`, `qwen3.5:4b` | The local language model |
| `NAUTILUS_DEVICE` | `auto` | `cpu` or `cuda` for the search models |
| `NAUTILUS_RERANKED` | `30` | Passages the cross-encoder reads |
| `NAUTILUS_PASSAGES` | `8` | Passages the language model gets |
| `NAUTILUS_TRANSLATE` | `true` | Search with an English version of the question |

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/ask` | Cited answer as JSON, optionally with earlier turns or limited to some papers |
| `POST /api/v1/ask/stream` | The same as server-sent events while it is written |
| `POST /api/v1/search` | Passages only |
| `POST /api/v1/reports` | Turns the animal counts of AquaVision into an observation with cited background |
| `POST /api/v1/questions/{id}/feedback` | Helpful or not |
| `GET /metrics` | Prometheus: questions, refusals, sentences without a source, duration per step |

```bash
curl http://127.0.0.1:8000/api/v1/ask -H "Content-Type: application/json" \
  -d '{"question": "How does DeepLeng change direction with a single thruster?"}'
```

Questions, answers, sources and times are stored in the database. In the metrics, a falling relevance of the best
passage shows that people ask about things that the collection does not cover.

## The collection

52 arXiv papers, all under CC BY or CC BY-SA: underwater vision (10), underwater navigation (6), vehicle control (6),
autonomous vessels (5), coral reefs (5), ship energy (5), marine mammals (4), vessel traffic (4), marine debris (3),
sonar (3) and underwater acoustics (1).

The PDFs are not in this repository; [`corpus/documents.json`](corpus/documents.json) holds title, authors, licence and
checksum, and `nautilus download` fetches them.

## The question set

[`evaluation/questions.jsonl`](evaluation/questions.jsonl) has 130 questions, each in English and Turkish.

| Type | Questions | Example |
|---|---:|---|
| Direct | 76 | How does DeepLeng change direction with a single thruster? |
| Several papers | 20 | What weaknesses of the collision regulations at sea do the papers point out? |
| Comparison | 18 | Do the papers agree on whether image enhancement helps underwater object detection? |
| Unanswerable | 16 | How many hours does the battery of DeepLeng last? |

The evidence is stored as **quotes, not passage numbers**. A quote has a fixed position in the paper, so any way of
cutting the text can be scored with the same questions. A passage counts as a hit when it contains at least half of
the quote. A test checks that every quote exists.

One third of the questions (dev) was used for all decisions, two thirds (test) only for the results above.

## Experiments

All choices were made on the 38 answerable dev questions. With so few questions, differences below about
0.1 are noise, so ties went to the simpler or smaller option.

**Passage size.** Recall@5 says that the longest passages are best, but only because five long passages hold more
text. The language model reads a fixed amount, so the fair question is how many of the needed facts fit into
2,048 tokens. By that measure short passages win clearly.

| Passages (recursive cut, dense search only) | Recall@5 | Facts within 2,048 tokens |
|---|---:|---:|
| 1024 tokens | **0.72** | 0.46 |
| 768 | 0.67 | 0.45 |
| 512 | 0.54 | 0.49 |
| 256 | 0.56 | 0.65 |
| 128 | 0.59 | **0.70** |

Behind the complete search, 256 tokens came out ahead of 128 (0.85 against 0.78). Cutting at headings or at changes of
meaning gave no clear gain over the simple recursive cut.

**Embedding model.** Alone, BGE-M3 handles Turkish questions best. Behind the complete search, the half as large
multilingual-e5-base finds as much (Recall@5 0.81 against 0.82 in English, 0.76 for both with translated Turkish
questions), so it is used.

**Turkish questions.** Word search cannot match Turkish words with English papers, and both the embedding model and
the cross-encoder lose accuracy across languages. Translating the question first costs about half a second and brings
Turkish close to English.

**What did not help.** Allowing at most one or two passages per paper, meant for questions about several papers, lowered
recall (0.81 to 0.76 and 0.68). Reading 50 instead of 30 candidates with the cross-encoder gained 0.02 and costs two
thirds more time.

## Checking the answers

Three checks, from cheap to expensive:

1. **Counting.** Does every sentence name a source, and is the passage with the known quote among the cited ones?
2. **A language inference model** (mDeBERTa) compares each sentence with its cited passages and says whether they
   support it. It accepts only 62% of the English sentences.
3. **Grading.** All 260 answers were compared one by one with the reference answer and the quotes, automatically:
   correct, partly correct, wrong or refused.

The second check is too strict. A closer look at 16 randomly drawn sentences that it rejected, again automatic, found
11 of them backed by the cited passage and 5 not ([the 16 cases](evaluation/support_sample.jsonl)). One of the five came
from an answer that had been graded correct, so the grades were corrected as well. If this ratio holds for all rejected
sentences, and the accepted ones are right, about 11% of all sentences are not backed by their source. With only 16
cases the true value may lie between 5% and 19%. The typical fault is a wrong source number or two facts mixed
together, not free invention.

**A check by a person is prepared, but not done yet.** `uv run nautilus evaluate sample` draws 30 answers into a table
with an empty verdict column. Once it is filled in, `uv run nautilus evaluate agreement` compares these verdicts with
the stored grades (Cohen's kappa).

Reports with all numbers are in [`reports/`](reports). Repeat them with
`uv run nautilus evaluate chunking|options|search|latency|answers`.

## Project layout

```text
corpus/documents.json       the papers: title, authors, licence, checksum
evaluation/                 questions with quotes, grades, sampled sentences
reports/                    all measurements as JSON, and the figure
scripts/figures.py          draws the figure
src/nautilus/
  corpus.py parsing.py      download, clean text with pages and sections
  chunking.py models.py     passages, embedding models, cross-encoder
  bm25.py fusion.py         word search, rank fusion
  pipeline.py store.py      build the index, PostgreSQL with pgvector
  answer.py llm.py          prompt, sentences with sources, refusals, Ollama
  service.py                search, reranking and answering in one place
  report.py                 observation from the counts of AquaVision
  api.py cli.py static/     HTTP API, command line, web page
  evaluation.py             recall, MRR, nDCG with intervals
  experiments.py            chunk sizes, models, search steps, latency
  generation.py faithfulness.py   measures of the answers
tests/
```

## Design decisions

- **No RAG framework.** Every step is a few dozen lines that can be read, measured and replaced. This is how the odd
  result about passage sizes came to light.
- **PostgreSQL instead of a vector database.** Papers, vectors, questions and feedback live in one place, and exact
  search is fast enough for some thousand passages.
- **Keyword index in memory.** It is built at the start from the stored passages and cannot get out of step with them.
- **A small local model.** The papers stay on the machine and a question costs nothing. The price is weaker Turkish.
- **One request instead of an agent.** The questions of this collection are answered by one good search. Questions about
  several papers would profit from a second one, see [Limits](#limits).
- **Passages are quoted material.** The prompt tells the model to ignore instructions inside them, and the page shows
  text from papers as text, never as HTML.

## Limits

- **Questions that need several papers are the weak point.** English Recall@5 is 0.50 there against 0.88 for direct
  questions. One search with one question rarely finds both halves of the evidence.
- **Turkish answers are worse than English ones**, although the search finds almost as much. The small language model
  mistranslates technical terms and sometimes turns a sentence around.
- **Questions and grades have not been reviewed by a marine expert.** A script checks that every quote exists. The
  questions tend to be about facts that are stated clearly in one place.
- **One question was replaced after the test run**, because the papers did answer a question that was meant to have no
  answer. Nothing else in the system or the questions was changed after looking at test answers.
- Refusals are recognised by a marker or by typical wording. In Turkish, 3 of 11 refusals were phrased differently and
  are shown as a normal answer.
- Figures and scanned pages are not read. Tables become plain lines of text.
- The papers are preprints; the system repeats what they say, right or wrong.

## Tests

```bash
uv run pytest            # needs the database; small stand-ins replace the neural models
uv run pytest -m "not db"
```

[GitHub Actions](.github/workflows/ci.yml) runs them with a real PostgreSQL on every push. They cover the cleaning of
pages, positions of passages, the scores against hand-made examples, citations and refusals, streaming, follow-up
questions and a failing language model.

## Licence

Code: MIT. The papers keep their own licences, listed in `corpus/documents.json`; the quotes in the question set
come from them. Models: [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) (MIT),
[bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache 2.0),
[Qwen3.5](https://ollama.com/library/qwen3.5) (Apache 2.0); only for the experiments
[BGE-M3](https://huggingface.co/BAAI/bge-m3) and
[mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) (both MIT).
