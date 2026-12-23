# Evaluation: 500 questions, claim checks, chunking, load

Everything here is retrieval and rule checks. **No language model was called**, so no result on this page
says how good a written answer is. That was measured separately on 48 questions (see the README).
Local runs: two shared CPU cores, Postgres 16.16, pgvector 0.8.0.

## The 500 questions

`samples/eval/cases.jsonl`: 282 with an answer, 218 without one.

| source | questions | reviewed by |
|---|---|---|
| the sample handbook | 157 | their author only. **No second person has checked them** |
| SQuAD 2.0 dev split, 12 articles | 343 | the crowd workers of the original dataset |

| retrieval (`python -m bench.quality_bench --mode ...`) | right place first | every needed place in top 5 | right document in top 5 |
|---|---|---|---|
| hybrid | 215 of 282 (76%) | 263 (93%) | 269 (95%) |
| hybrid + rerank | 247 (88%) | 275 (98%) | 278 (99%) |
| adaptive | 248 (88%) | 274 (97%) | 277 (98%) |

The weakest group is questions in everyday words: the right place is first for 34 of 45, and in the top 5 for 42.
The handbook questions were partly used to choose `MIN_DENSE_SCORE`. The SQuAD ones were not.

**Refusing before the model is called:** 15 of 218 unanswerable questions (7%) were stopped, and no
answerable one was. That low number is a choice. SQuAD's unanswerable questions are written to sound
right for the paragraph, so similarity cannot catch them, and the prompt has to. How often the model then
refuses has to be measured with a model: `python -m bench.quality_bench --answers 100` asks 100 of the questions
and needs `LLM_API_KEY`. **Not run.**

## Checking each sentence of an answer

`VERIFY_CLAIMS=true` compares every sentence with the passages it cites (`app/verify.py`). A sentence that fails
gets "(not confirmed by the cited passage)" behind it, the `done` event lists it, and the answer is not cached.
The mistakes below were **made on purpose, by script**, so the table says what kind of error the check can
see. It does not say how often a real answer is wrong.

| sentence | flagged, handbook answers | flagged, SQuAD sentences |
|---|---|---|
| true sentence | 0 of 32 (0%) | 0 of 300 (0%) |
| number changed | 26 of 26 (100%) | 270 of 300 (90%) |
| wrong passage cited | 30 of 32 (94%) | 300 of 300 (100%) |
| no citation | 32 of 32 (100%) | 300 of 300 (100%) |
| citation that does not exist | 32 of 32 (100%) | 300 of 300 (100%) |
| sentence from another document | 32 of 32 (100%) | 299 of 300 (100%) |
| meaning reversed | 0 of 15 (0%) | 0 of 146 (0%) |

It is blind to meaning: "allowed" turned into "not allowed" always passes. It is a filter for invented numbers and
wrong citations, not a proof. The cost: the answer is held back until it is complete, so nothing appears word by word.

## Chunking

172 answerable SQuAD questions over 12 whole articles, so chunks have to be cut out of long text.

| chunking | retrieval | chunks | answer in 1st | in top 3 | in top 5 | tokens the model reads |
|---|---|---|---|---|---|---|
| fixed_128 | hybrid | 429 | 68.6% | 87.8% | 93.6% | 638 |
| fixed_128 | hybrid_rerank | 429 | 84.9% | 94.8% | 97.7% | 638 |
| fixed_256 | hybrid | 247 | 69.8% | 90.1% | 94.2% | 1271 |
| fixed_256 | hybrid_rerank | 247 | 77.3% | 93.0% | 93.6% | 1270 |
| fixed_512 | hybrid | 125 | 65.7% | 90.7% | 95.9% | 2512 |
| fixed_512 | hybrid_rerank | 125 | 75.0% | 91.3% | 95.9% | 2531 |
| sentence_256 | hybrid | 273 | 73.8% | 89.0% | 93.0% | 1174 |
| sentence_256 | hybrid_rerank | 273 | 84.9% | 94.2% | 95.3% | 1171 |
| recursive_256 | hybrid | 325 | 79.1% | 92.4% | 95.3% | 995 |
| recursive_256 | hybrid_rerank | 325 | 88.4% | 96.5% | 97.7% | 1000 |
| recursive_512 | hybrid | 151 | 69.8% | 91.9% | 95.3% | 2160 |
| recursive_512 | hybrid_rerank | 151 | 81.4% | 95.9% | 96.5% | 2208 |
| semantic_256 | hybrid | 326 | 72.7% | 90.1% | 93.0% | 955 |
| semantic_256 | hybrid_rerank | 326 | 86.6% | 94.8% | 97.1% | 937 |
| parent_child | hybrid | 583 | 88.4% | 94.8% | 95.3% | 1497 |
| parent_child | hybrid_rerank | 583 | 91.9% | 97.7% | 98.8% | 1450 |

- `parent_child` is best: it searches passages of 128 tokens and gives the model the 512 tokens around the hit.
  It costs about 50% more reading for the model and twice the rows.
- `semantic_256` (cut where the meaning changes) is no better than `recursive_256` and needs an embedding per
  sentence to build.
- One dataset with 172 questions, so a gap of two or three points is within noise. The default stays
  `recursive_256` until `parent_child` also wins on real documents.

## Rewording a question before refusing

`QUERY_REWRITE_ENABLED=true` asks the model for a formal version of the question when nothing was found, and searches
once more. The code paths are tested with a stand-in model. Its effect on quality is **not measured**, because that
needs a real one.

## Load

`python -m bench.load_bench http://localhost:8000 --ask`, one server process with the test program on the same two
cores and a stand-in language model that answers at once. "Out of time" counts adaptive searches that ended
without a check, which `/ask` refuses.

| request | users | requests | errors | out of time | p50 ms | p95 ms | answers per second |
|---|---|---|---|---|---|---|---|
| /search bm25 | 10 | 300 | 0 | 0 | 69 | 325 | 46 |
| /search bm25 | 50 | 300 | 0 | 0 | 337 | 628 | 133 |
| /search bm25 | 100 | 300 | 0 | 0 | 394 | 1265 | 182 |
| /search hybrid | 10 | 300 | 0 | 0 | 91 | 140 | 107 |
| /search hybrid | 50 | 300 | 0 | 0 | 455 | 684 | 107 |
| /search hybrid | 100 | 300 | 0 | 0 | 967 | 1361 | 93 |
| /search adaptive | 10 | 100 | 0 | 7 | 1280 | 3696 | 6 |
| /search adaptive | 50 | 100 | 0 | 2 | 4595 | 14350 | 7 |
| /search adaptive | 100 | 100 | 0 | 7 | 3364 | 6605 | 15 |
| /search hybrid_rerank | 10 | 100 | 0 | 0 | 3213 | 3664 | 3 |
| /search hybrid_rerank | 50 | 100 | 0 | 0 | 13245 | 22863 | 3 |
| /search hybrid_rerank | 100 | 100 | 0 | 0 | 23462 | 30622 | 3 |
| /ask hybrid, cold cache | 10 | 149 | 0 | 0 | 235 | 336 | 41 |
| /ask hybrid, warm cache | 10 | 149 | 0 | 0 | 68 | 105 | 141 |
| /ask hybrid, cold cache | 50 | 149 | 0 | 0 | 1200 | 1427 | 41 |
| /ask hybrid, warm cache | 50 | 149 | 0 | 0 | 392 | 739 | 109 |
| /ask hybrid, cold cache | 100 | 149 | 0 | 0 | 1943 | 3811 | 38 |
| /ask hybrid, warm cache | 100 | 149 | 0 | 0 | 579 | 1343 | 105 |

- Search without the reranker handles about 100 requests a second.
- The reranker is the limit: about 3 a second on two cores. With more people than that, answers queue for
  tens of seconds. Use `hybrid`, more cores, or `adaptive`, which bends but also gets slow.
- A cached question is answered about three times faster. With a real language model the gap is seconds.
- The first load test showed adaptive refusing 30% of questions under load, although a passage was already known to
  be close in meaning. It now accepts that as evidence, and 2 to 7% remain.
- A million chunks was **not** tried: vectors, text and indexes need more disk and memory than this machine has.

## Other datasets

BEIR test splits on a GitHub runner, `recursive_256`, original model. nDCG@10:

| retrieval | SciFact (5,183 documents) | NFCorpus (3,633) | FiQA (57,638) |
|---|---|---|---|
| vectors | 0.699 | 0.334 | **0.368** |
| BM25 | 0.694 | 0.324 | 0.237 |
| hybrid | 0.711 | 0.359 | 0.342 |
| hybrid + rerank | 0.717 | **0.363** | 0.366 |
| adaptive | **0.720** | 0.363 | 0.366 |

**Hybrid is not always better.** On FiQA, questions about money in everyday words, BM25 is weak and equal weights pull
the vectors down from 0.368 to 0.342. A lower `LEXICAL_WEIGHT` would suit such a collection.

### The vector index

FiQA, 71,744 chunks, the 10 nearest compared with an exact scan:

| vector index | recall@10 of the exact result | p50 ms | p95 ms |
|---|---|---|---|
| exact scan | 1.000 | 150.1 | 158.9 |
| HNSW, ef_search 10 | 0.793 | 0.9 | 1.3 |
| HNSW, ef_search 20 | 0.876 | 1.0 | 1.3 |
| HNSW, ef_search 40 | 0.934 | 1.2 | 1.5 |
| HNSW, ef_search 100 | 0.976 | 1.7 | 2.2 |
| HNSW, ef_search 200 | 0.991 | 2.3 | 3.2 |
| HNSW, ef_search 400 | 0.997 | 3.6 | 5.0 |

The default of 100 finds 97.6% at a hundredth of the exact scan's time. On the smaller NFCorpus (6,936 chunks) 200 and
more took as long as the exact scan (about 17 ms).
