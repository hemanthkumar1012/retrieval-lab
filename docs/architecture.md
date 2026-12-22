# Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /ask| API[FastAPI]
    API --> E[Embed query]
    E --> SC{Semantic cache<br/>Postgres or Redis}
    SC -- hit --> S[Stream cached answer]
    SC -- miss --> R[Retrieve]
    R --> D[Dense: pgvector HNSW]
    R --> L[Lexical: BM25 in Postgres]
    D --> F[RRF fusion]
    L --> F
    F --> X[Cross-encoder rerank]
    X --> N{Best passage<br/>good enough?}
    N -- no --> S
    N -- yes --> G[LLM stream]
    G --> S
    G -->|store answer| SC
```

## Decisions worth knowing about

**Postgres for both retrievers.** One database holds vectors and the full-text
index, so a chunk is written once and there is no second system to keep in sync.
Postgres has no BM25 of its own and Supabase does not offer the extensions that add it, so
the statistics live in two ordinary tables: `chunk_terms` (an inverted index: term, chunk, count)
and `chunk_lengths`. A trigger fills them from the chunk's `tsvector`, so stemming and stop words
are the same as before and no write path can forget them. `bm25_search` scores with one query.
The first version used `ts_rank_cd`, which has no inverse document frequency. It is still there as
`LEXICAL_RANKER=ts_rank`, so the benchmark can measure the difference.

**Rank fusion, not score fusion.** Cosine similarity and BM25 scores live on
unrelated scales. Reciprocal rank fusion needs no calibration and has a single
constant (k=60).

**Lexical weight.** Fusion is weighted: the vector list counts 1.0 and the keyword list
`LEXICAL_WEIGHT`. The README has the sweep.

**Collections.** Every document and chunk belongs to one: `scifact`, `handbook`, or a visitor's
`ws_...` workspace. Vector search, BM25 statistics and the semantic cache are all scoped to it. BM25
has to be: a word that is rare in one set of documents can be common in another. Collections under
2,000 chunks skip the shared HNSW index and are compared exactly, which is faster at that size
and cannot miss a neighbour.

**Workspaces without a login.** The first upload returns a random 128-bit id that works like a
password. It travels in a header or request body, never in a URL, so it does not end up in logs, the
browser history or a shared link. Documents expire after 24 hours and expired ones are deleted before
any workspace is read. A real product would tie the workspace to a signed-in user instead.

**Replacing a document.** `PUT /documents/{id}` stores a new version under the same id. Embedding happens
first and changes nothing. One transaction then removes the chunks that are gone, adds the new ones and
leaves the rest alone, so a search sees the whole old version or the whole new one. Chunks have a key made
from their text and place, and an unchanged chunk keeps its row and its embedding if the model, the text
preparation and the chunker are the same. Embeddings are reused only within the same document. There is no
queue: a document is small enough to finish inside the request, and a retry of the same job does nothing.

**Corpus revisions.** A trigger raises a counter for the collection whenever its documents change in any way.
`/ask` reads it before searching and puts it in the cache scope with the reader's groups, the models and the
thresholds. If a document changes while an answer is being written, the answer is stored under the old
revision, where nobody looks. Before this, such an answer could be served for up to an hour.

**Permissions (optional).** With `AUTH_ENABLED=true` an API key decides the tenant and the groups, and a tenant
field in the body can only be refused, never obeyed. A document can be limited to groups. The filter is part of
the SQL of each search, before ranking, and BM25 counts only visible documents, so neither results nor scores
give away that a hidden one exists. Keys are looked up on every request, so revoking works at once.

**Light parsers instead of Unstructured.** Unstructured was the first choice. With only its Word
support the install grew from 217 MB to 580 MB, and a Vercel function may have 500 MB. pypdf,
python-docx and lxml cover the same formats in about 20 MB. What is lost: OCR for scans and table
detection in PDFs.

**Chunks never cross a page or heading.** Each chunk then has exactly one place to cite. The cost is
that a sentence running over a page break is split. The heading is repeated in every chunk of its
section, which also helps retrieval.

**Two chances to say no.** Before the model is called, the best passage must score at least
`MIN_RERANK_SCORE` with the cross-encoder or be close in meaning (`MIN_DENSE_SCORE`). That stops
unrelated questions for free. Questions that sound right but have no answer get past it, so the
prompt also gives the model an exact sentence to refuse with. Refusals are never cached.

**Skipping the reranker without skipping the check.** The refusal gate needs a cross-encoder score, so
an adaptive mode that merely returned the hybrid order would switch refusals off. Confident routes
therefore look at both kinds of evidence: a passage that is close in meaning is enough, and
otherwise three passages are scored. Those scores may only approve: a low one triggers the normal full
rerank, which decides exactly as `hybrid_rerank` does. If scoring fails or runs out of time, the evidence
is `unchecked` and the app refuses. Adaptive answers have their own cache scope, which includes a hash
of the thresholds. The time budget is checked before scoring starts, because a running ONNX call
cannot be interrupted.

**Checking an answer sentence by sentence (optional).** With `VERIFY_CLAIMS=true` the answer is buffered, because a
sentence that has been streamed cannot be taken back. Plain rules then compare each sentence with the passages it
cites: numbers, words, and whether the citation exists. They were chosen over a second model call because they
are free, repeatable and quick, and their blind spot (meaning) is documented in [evaluation.md](evaluation.md).

**Small passages to search, larger ones to read.** `parent_child` stores the surrounding 512 tokens next to each
128-token chunk in `chunks.parent`. Search and citations use the small one, the prompt gets the large one, once
even if several of its children were found.

**One index per embedding model.** Vectors of two models cannot be compared. Another model's chunks are stored under
`strategy@model`, so both indexes exist side by side and `EMBED_MODEL` switches the query model and the index in one
step, and back. Replacing a document removes its chunks from the other indexes, since missing is better than
outdated.

**Fetching pages safely.** `app/fetch.py` opens addresses that visitors type, so it only connects to
public IPv4 addresses on ports 80 and 443. It connects to the address it checked instead of
resolving the name twice, and checks every redirect again.

**Iterative HNSW scans.** All strategies share one HNSW index and pgvector applies the
`strategy` filter after the index scan. Without iterative scans a query for 40 chunks
returns only the ones among the ~40 nearest *across all strategies* that match, a fraction of
what was asked, and dense recall in the benchmark would be understated for every
configuration. `dense_search_vec` turns on `hnsw.iterative_scan` per transaction (needs
pgvector 0.8+), and `tests/test_sql_integration.py` guards it in CI.

**Strategy column on `chunks`.** Several chunkings of the same corpus coexist, which
is what lets the benchmark compare them on identical data without re-creating tables.

**Doc-level evaluation.** SciFact relevance labels are per document, but retrieval is per
chunk. The benchmark collapses chunk hits to documents (first occurrence wins) before
computing recall, MRR and nDCG.

**One database for everything.** The semantic cache and the rate-limit counters are plain tables
next to the documents (`semantic_cache`, `rate_limits`), so the live demo needs no Redis. Redis
stays supported through `REDIS_URL`; `app/cache.py` picks the backend at startup.

**Semantic cache scope.** Entries are keyed by tenant, collection, chunking strategy, retrieval mode and version (see corpus revisions) as well
as by query embedding, so changing the retrieval configuration never serves a stale answer
from a different one. Lookup is a linear scan over at most 2000 entries; beyond that it
should become an ANN index.

**Latency accounting.** Every retrieval returns per-stage timings (dense, lexical, fusion,
rerank). The benchmark reports p50/p95 of the total, and `/search` and `/ask` expose the
breakdown so regressions can be pinned to a stage.

## Failure modes

- No `LLM_API_KEY`: `/ask` still returns retrieved sources and a notice instead of failing.
  Nothing is written to the cache in that case.
- Cache entries expire after `CACHE_TTL_SECONDS`, and every write trims the cache to the newest
  2000 entries.
- Re-ingesting a document replaces its chunks for that strategy only.

## Known limitations

- Chunk sizes are counted in `cl100k_base` tokens, but `bge-small` and the cross-encoder
  truncate at 512 *wordpiece* tokens, which is usually a larger count for scientific text.
  The 512-token strategies can therefore be cut short at embedding time. Most SciFact
  abstracts are shorter than that, so the effect is small there, but it is not zero.
- The benchmark reranks the top 40 fused chunks (it needs 40 to end with 10 documents), the API
  reranks 20. Latency numbers from `make bench` describe the former.
- The models are int8-quantised. `models/PARITY.md` shows vectors stay close to the originals
  (cosine 0.98), but only the SciFact benchmark says what that costs in recall.
- The rate limiter is a fixed window per client IP and fails open if the cache database is down.
- On a serverless host the first request after idle pays for loading the models.
- Scanned PDFs have no text layer and are rejected. Multi-column PDFs can come out in the wrong order.
- The refusal thresholds were chosen on fewer than 150 hand-written questions, and they belong to the
  default embedding model. Another model needs its own.
- The claim checks cannot see a reversed meaning.
- Uploads are embedded inside the request, so one document is limited to 250 chunks.
