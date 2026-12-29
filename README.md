# retrieval-lab

[![ci](https://github.com/hemanthkumar1012/retrieval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hemanthkumar1012/retrieval-lab/actions/workflows/ci.yml)

Ask questions over your own documents and get answers that cite the page they came from. Hybrid
search in plain Postgres (pgvector + BM25), cross-encoder reranking, a semantic cache and answers
streamed over SSE. Every retrieval choice is measured, and the app says so when the documents do
not hold the answer.

**Live demo: https://retrieval-lab1.vercel.app**

Search in one of three places:

- **Your documents:** upload PDF, Word, HTML, Markdown or text files, or add a public web page. They
  go into a private workspace that is deleted after 24 hours. No login.
- **Company handbook:** a sample set of four files (PDF, Word, HTML, Markdown) from an invented company.
- **Science papers:** 5,183 abstracts from BEIR SciFact, the set used for the benchmark.

Press *Why this passage?* under any result to see the BM25 sum behind it: what each word of the question
added, how rare it is, and how the two lists were joined (`app/explain.py`).

Watch each stage's time, then open *Compare modes* to see how meaning search, keyword search, fusion
and reranking order the same results. The *Benchmarks* page charts the measured results below.
Questions about the public sets have shareable links (`/?q=...&mode=hybrid`), and keys `/` and `1` to
`4` focus the search box and pick a mode.

## What the measurements changed

| | before | after |
|---|---|---|
| keyword search, nDCG@10 on SciFact | 0.421 | **0.694** |
| keyword search, median time | 54 ms | **6 ms** |
| hybrid search at equal weights, nDCG@10 | 0.627 | **0.711** |

The benchmark showed that Postgres `ts_rank_cd` was a weak keyword ranker, bad enough to pull hybrid
search below vector search alone. Replacing it with real BM25, written as one SQL query over a small
inverted index, fixed that. Both versions ran on the same machine in the same run.


**Web search:** tick *Also search the web* to combine the knowledge base with live web results. The
model writes one cited summary and says where the two disagree. It uses Tavily when `TAVILY_API_KEY`
is set (free tier) and Wikipedia otherwise. Web answers skip the semantic cache.

![Home page with the pipeline guide](docs/screenshots/home.png)
![An answered question with its cited source and the BM25 working behind it](docs/screenshots/answer.png)

## Stack

Python 3.12, FastAPI, Postgres + pgvector 0.8 (HNSW) on Supabase, ONNX Runtime with int8
models (no PyTorch at runtime), deployed as one Vercel function. The semantic cache and the
rate limiter live in the same Postgres database; with `REDIS_URL` set they use Redis instead
(that is what `docker compose` does). The front end is plain HTML, CSS and JavaScript served by
the API, no build step. It is a few small ES modules (`app/static/*.js`) and hand-drawn SVG charts.

## How retrieval works

1. **Dense**: `bge-small-en-v1.5` embeddings (int8 ONNX), cosine distance through an HNSW index.
2. **Keywords**: BM25 (k1 = 1.2, b = 0.75) in plain SQL. A trigger keeps an inverted index in
   `chunk_terms`, so it needs no Postgres extension and runs on Supabase's free plan.
3. **Fusion**: reciprocal rank fusion over the two candidate lists (k=60, equal weights).
4. **Rerank**: `ms-marco-MiniLM-L-6-v2` cross-encoder (int8 ONNX) over the fused top 20.
5. **Refuse or answer**: if no passage is close in meaning (`MIN_DENSE_SCORE`) and the best one also scores
   below `MIN_RERANK_SCORE`, the app says it could
   not find the answer and never calls the model. Otherwise the model answers from the passages, with
   an exact sentence to use when they do not help.

Three more options are off by default: `VERIFY_CLAIMS` marks sentences whose numbers, words or citations the cited
passage does not support, `QUERY_REWRITE_ENABLED` rewords a question before refusing it, and the `parent_child`
chunker searches small passages but lets the model read the text around them.

There is also an optional **adaptive** mode, off by default (`ADAPTIVE_ENABLED=true`). It skips the full
rerank when both searches already agree, and still scores three passages so that it can refuse. See
[Adaptive retrieval](#adaptive-retrieval).

Uploaded files are split by page (PDF) or heading (Word, HTML, Markdown), and chunks never cross one,
so every citation points at a single place.

Chunking strategies (`fixed_128/256/512`, `sentence_256`, `recursive_256/512`, `semantic_256`, `parent_child`) are stored
side by side in the `chunks` table, keyed by a `strategy` column, so they can be compared
on identical data. See [docs/architecture.md](docs/architecture.md) for the design notes.

## Quick start

```bash
cp .env.example .env          # set LLM_API_KEY if you want generated answers
make up                       # postgres + redis
pip install -r requirements.txt
make bench-quick              # ~100 queries, two chunking strategies
python -m app.load_samples    # the sample handbook
```

Then run the API and open http://localhost:8000:

```bash
make run
curl -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "does vitamin D reduce fracture risk", "mode": "hybrid_rerank"}'
curl -N -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"query": "does vitamin D reduce fracture risk"}'
```

`/ask` streams `meta` (sources, per-stage timings, cache hit or miss), then `token`
events, then `done`. Any OpenAI-compatible endpoint works through `LLM_BASE_URL`.
Everything also runs in Docker: `docker compose up --build`.

The models ship in `models/` as int8 ONNX files (56 MB). `scripts/export_models.py` rebuilds them
from the original weights and writes `models/PARITY.md`, which compares them with the PyTorch
versions. Run it from the **export-models** workflow, not on every push.

## Benchmarks

```bash
make bench          # all strategies x all retrieval modes -> bench/results/scifact.md
make cache-bench    # threshold sweep for the semantic cache -> bench/results/cache.md
```

Reported per configuration: recall@1/5/10, MRR@10, nDCG@10 and p50/p95 latency
(query embedding included). Chunk hits are collapsed to documents before scoring,
because SciFact labels are per document. To get enough chunks for that, the reranked mode
reranks the top 40 fused chunks here while the API reranks 20, so its latency is a little higher.

### Results

BEIR SciFact test, all 300 queries, `recursive_256` chunks, int8 ONNX models, on a GitHub runner (two
shared CPU cores, so treat latency as an upper bound; the database was local to it). Run to run the
numbers move by about 0.005.

| retrieval | keyword scoring | keyword weight | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| dense | | | 0.566 | 0.744 | 0.810 | 0.670 | 0.697 | 7 | 8 |
| keywords | ts_rank_cd | | 0.267 | 0.498 | 0.579 | 0.373 | 0.421 | 54 | 140 |
| keywords | **BM25** | | 0.560 | 0.755 | 0.815 | 0.660 | **0.694** | 6 | 10 |
| hybrid | ts_rank_cd | 1 | 0.477 | 0.705 | 0.758 | 0.591 | 0.627 | 62 | 147 |
| hybrid | ts_rank_cd | 0.1 | 0.577 | 0.755 | 0.813 | 0.678 | 0.704 | 62 | 143 |
| hybrid | **BM25** | 1 | 0.574 | 0.771 | 0.830 | 0.679 | **0.711** | 12 | 19 |
| hybrid | BM25 | 0.5 | 0.571 | 0.773 | 0.820 | 0.678 | 0.708 | 12 | 17 |
| hybrid | BM25 | 0.25 | 0.572 | 0.766 | 0.828 | 0.676 | 0.708 | 12 | 18 |
| hybrid | BM25 | 0.1 | 0.584 | 0.755 | 0.825 | 0.683 | 0.712 | 12 | 18 |
| hybrid + rerank | BM25 | 1 | 0.567 | 0.781 | 0.833 | 0.673 | 0.706 | 705 | 803 |
| hybrid + rerank | BM25 | 0.1 | 0.570 | 0.765 | 0.814 | 0.668 | 0.699 | 708 | 818 |

What this says:

- **BM25 is as good as the vectors here.** The missing piece in `ts_rank_cd` was inverse document
  frequency, which makes rare words count more than common ones.
- **Hybrid is a small step above either one alone** (0.711 against 0.697 and 0.694). With two good
  lists the fusion weight stops mattering, so both count equally.
- **On SciFact the reranker does not improve the ranking** and costs about 0.7 s. It stays the
  default for two reasons below: it does help on ordinary documents, and its score is what lets the
  app refuse. Pick *Hybrid* for speed.
- Chunking strategy mattered much less than the retrieval mode (nDCG@10 between 0.687 and 0.702 for
  three strategies with vector search).

The cost of BM25 is disk: the inverted index for SciFact takes 107 MB next to 58 MB for the chunks.

### The sample handbook

`make handbook-bench` asks 48 hand-written questions (`samples/questions.jsonl`). 32 have an answer at
one known page or heading, 16 have none.

| retrieval | right place first | in top 3 |
|---|---|---|
| dense | 91% | 97% |
| keywords, ts_rank_cd (many tied scores, so it depends on their order) | 75 to 81% | 94% |
| keywords, BM25 | 88% | 97% |
| hybrid | 88% | 97% |
| hybrid + rerank | **97%** | **100%** |

The app refuses before calling the model only when both models find nothing: the cross-encoder scores
below -8 and no passage reaches 0.50 cosine similarity. The first version used the cross-encoder alone. It
stopped none of these 32 questions, but they are formally worded. On new questions written the way people
type ("wine with dinner on a work trip, will you pay") it wrongly refused 27 of 50. The two-signal rule
refuses none of them. It also lets more unanswerable questions through to the model (15 of the 23 in those
sets), and there the prompt has to decline. The sets are small and hand-written (`samples/casual_cases.jsonl`).

### Adaptive retrieval

`mode: "adaptive"` runs both searches, then reranks only if they disagree, the question is very short,
or the shared first passage covers under 80% of its words. A question with an identifier such as
`KS-5003` keeps keyword order when the first match contains it. On 400 SQuAD 2.0 questions from 35
articles that were not used to choose the threshold (local run, two shared CPU cores, retrieval time only):

| method | right passage first | nDCG@10 | p50 ms | p95 ms | mean ms |
|---|---|---|---|---|---|
| hybrid | 0.754 | 0.863 | 18 | 23 | 19 |
| hybrid + rerank (20 passages) | 0.898 | 0.932 | 492 | 581 | 486 |
| adaptive | 0.898 | 0.932 | 460 | 573 | 367 |

It gives the reranker's quality with 24% less time on average. The slowest questions gain nothing,
because they are the ones that still need reranking. It made the same refusal decision as always
reranking on every question. The reranker matters far more here than on SciFact, which is why it is not
simply switched off. On SciFact, where reranking adds nothing, adaptive matched it with 12% less time, but
plain hybrid was just as good and far faster. The gain depends on the documents, so the mode stays opt-in.
`make adaptive-bench` runs it on the handbook, and [docs/upgrade-progress.md](docs/upgrade-progress.md)
has the full evidence.

### 500 questions, other datasets and load

| | result |
|---|---|
| right document in the top 5, 282 answerable questions | 99% with the reranker, 95% without |
| answerable questions wrongly refused | 0 of 282 |
| unanswerable questions stopped before the model | 15 of 218, the prompt has to decline the rest |
| best chunking in a test of eight | `parent_child`, right passage first for 92% against 88% for the default |
| FiQA, 57,638 documents | vectors alone (0.368) beat hybrid (0.342), so hybrid is not always better |
| HNSW on 71,744 chunks | 97.6% of the exact result, about 90 times faster |
| 100 people at once, two CPU cores | about 90 hybrid searches a second, but only 3 with the reranker |

157 of the 500 questions were checked only by their author. Details, limits and commands:
[docs/evaluation.md](docs/evaluation.md).

### A fine-tuned embedding model

`make train` fine-tunes the embedder on SciFact's training questions, after removing overlaps with the test
questions. On 300 unseen questions vector search rose from 0.699 to **0.721** nDCG@10 (95% interval of the
difference +0.007 to +0.038), and a second subject did not suffer. It is not the default: the gain shrinks to noise
behind the reranker, and it needs its own refusal threshold. See [docs/embedding-model.md](docs/embedding-model.md).

### Answer quality

`bench/ragas_bench.py` sends the same 48 questions through the whole pipeline and scores the written
answers with [Ragas](https://docs.ragas.io). Run by the **evals** workflow with
`gemini-3.5-flash-lite`, 22 December 2026:

| measure | result |
|---|---|
| faithfulness (are the claims supported by the passages?), 32 answers | 0.990 |
| answer relevancy (does it answer the question?) | 0.885 |
| answerable questions wrongly refused | 0 of 32 |
| unanswerable questions refused, 29 December 2026 | 16 of 16 |
| of those, stopped before calling the model | 5 |

The refusal rule was loosened on 23 December, so the last two rows were measured again on 29 December with the
same model: 5 questions were stopped by the check and the model itself declined the other 11. The first three
rows are still from 22 December. To repeat only the refusals, start the workflow with `only: unanswerable`.

31 of the 32 answers scored 1.0 for faithfulness. The other, on who approves a Rs. 25,000 refund,
scored 0.67. Read these with care: the set is small and written for this demo, and the same model
wrote and judged the answers, so it may go easy on itself. Set `JUDGE_MODEL` to use another judge.

To run it, add a `GEMINI_API_KEY` repo secret and start the workflow (about 25 minutes).

## Semantic cache

Query embeddings are compared against recent cached queries (same strategy and mode).
Above `CACHE_THRESHOLD` cosine similarity the stored answer is replayed. In Postgres the lookup
is a pgvector distance query over at most 2000 entries; the Redis backend scans them in Python.
`make cache-bench` shows the trade-off: how many rephrasings hit, versus how often a
different question wrongly hits. Measured on SciFact claims (hard, since the questions are all
biomedical and similar):

| threshold | paraphrase hit | distinct question wrongly hits |
|---|---|---|
| 0.92 | 100.0% | 12.3% |
| 0.94 | 99.6% | 10.7% |
| 0.96 | 96.2% | 6.0% |
| 0.98 | 55.9% | 2.7% |
| 0.99 | 9.2% | 0.0% |

The default is 0.96: nearly all paraphrases still hit, and the wrong-answer rate is half of what
0.92 gives. Raise it if a wrong cached answer is worse than a slow one.

## Development

```bash
pip install -r requirements-dev.txt
make lint
make test
```

Unit tests cover parsing, page fetching, rank fusion, refusals, the evaluation metrics, the chunkers,
the rate limiter and the dependency lists, and need no database. `make smoke` ingests three documents into a running API and checks every
retrieval mode and the streaming endpoint (it adds three `smoke-*` documents to the
`fixed_128` strategy). `make test-sql` runs the retrieval SQL against a real pgvector (CI does the
same in a service container). CI runs lint, unit tests, the SQL tests, and the smoke test against
the full docker compose stack.

## Deploy

Supabase holds the data and Vercel runs the API. Both free plans are enough. Step by step, with
the environment variables, in [docs/deploy.md](docs/deploy.md). Set `ADMIN_TOKEN` on anything
public. Pushing to `main` redeploys, and the free Vercel plan limits how many deployments a day
you get, so batch changes into fewer pushes.

## Layout

```
app/        service: parsing, chunking, embeddings, fusion, retrieval, documents, cache, llm, api
app/static/ the web page (index.html, styles.css, app.js)
models/     int8 ONNX embedder and reranker, plus the parity report
bench/      benchmarks for retrieval, answers, claims, chunking, load and other models
train/      fine-tuning of the embedding model, with the log of the run
samples/    the sample handbook, its questions and the 500-question set
scripts/    model export, smoke test
tests/      unit and SQL tests
sql/        schema and migrations
docs/       architecture, evaluation, fine-tuning, permissions, deploy guide
```

## License

MIT
