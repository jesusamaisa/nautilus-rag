# Nautilus RAG

**Ask 52 open-access papers on ships, underwater robots, whales, reefs and sonar. The answer cites the paper and page
sentence by sentence, and marks a sentence that has no source.**

![Python](https://img.shields.io/badge/python-3.12-blue) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791) ![FastAPI](https://img.shields.io/badge/FastAPI-service-009688) ![Models](https://img.shields.io/badge/models-local%20only-5b6b73) ![License](https://img.shields.io/badge/license-MIT-green)

Questions can be asked in English or Turkish; the papers are in English. Retrieval is written by hand and measured
step by step on 130 questions whose evidence is an exact quote from a paper. Everything runs on one laptop: no API
key, no cost per question.

![A question with its cited answer and the passages it came from](docs/screenshot.jpg)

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

## Licence

Code: MIT. The papers keep their own licences, listed in `corpus/documents.json`; the quotes in the question set
come from them. Models: [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) (MIT),
[bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache 2.0),
[Qwen3.5](https://ollama.com/library/qwen3.5) (Apache 2.0); only for the experiments
[BGE-M3](https://huggingface.co/BAAI/bge-m3) and
[mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) (both MIT).
