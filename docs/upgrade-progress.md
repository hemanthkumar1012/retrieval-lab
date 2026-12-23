# Upgrade progress

| Phase | Status |
|---|---|
| 1. Measure and implement adaptive retrieval | Done. Opt-in, off by default, because the gain depends on the documents |
| 2. Document lifecycle and permissions | Done. Login is optional and off by default. Needs migration 003 |
| 3. Evidence quality and scale | Done, except what needs a paid model, a second reviewer or a bigger machine. See [evaluation.md](evaluation.md) |
| 4. Train and evaluate | Done. The tuned model is better on SciFact but not the default. See [embedding-model.md](embedding-model.md) |

## Phase 1: adaptive retrieval

Base commit `ffd625d`. Python 3.12.3, PostgreSQL 16.16 with pgvector 0.8.0, Redis 7.0.15, ONNX Runtime
1.20.1, two shared cores of an Intel Xeon at 2.10 GHz.

### What existed and what changed

| Capability | Before | Now |
|---|---|---|
| BM25, vector, hybrid, hybrid_rerank (`app/retrieval.py`) | existing | unchanged |
| Refusal gate (`has_evidence` in `app/llm.py`) | partial: approved any mode it did not know | unknown modes are refused, known modes unchanged |
| Router, evidence probe, time budget | missing | `app/adaptive.py` |
| Cache scope (`app/cache_scope.py`) | existing: tenant, collection, strategy, mode | adaptive adds a hash of its settings |
| Route, reason and fallback in logs and responses | missing | adaptive mode only, never any text |
| API contract tests | missing | `tests/test_api_contract.py` |

### How the threshold was chosen

The rule was fixed first: the lowest word coverage, in steps of 0.1, at which skipping the reranker costs at
most one point of top-1 accuracy. Data: 1,200 questions from 60 articles of the SQuAD 2.0 **train** split
(seed 7), over 2,656 paragraphs.

| coverage at least | questions | hybrid top 1 | rerank top 1 |
|---|---|---|---|
| any, searches agree | 646 | 91.8 | 94.1 |
| 0.6 | 562 | 93.1 | 94.8 |
| 0.7 | 436 | 94.7 | 95.9 |
| **0.8** | 335 | 95.8 | 96.7 |

The probe margin of 1.0 comes from another measurement: scoring the same passages in different batches
moved the int8 reranker's logits by up to 0.69.

### Held-out results (measured, retrieval time only)

SQuAD 2.0, CC BY-SA 4.0, `rajpurkar/SQuAD-explorer` at `eee5fdb`. SQuAD questions were written while looking
at the paragraph, so they share more words with it than real questions do, and they favour BM25.

**Run A.** Dev split, 35 articles, 800 questions, seed 13. This found that questions needing a rerank also
paid for the probe, which made p95 worse. The code was changed afterwards, the thresholds were not.

| method | top 1 | nDCG@10 | p50 ms | p95 ms | mean ms | wrongly refused (of 389) | unanswerable let through (of 411) |
|---|---|---|---|---|---|---|---|
| hybrid | 0.825 | 0.909 | 17 | 24 | 18 | 0 | 411 |
| rerank 20 | 0.936 | 0.967 | 523 | 684 | 527 | 1 | 409 |
| rerank 40 | 0.938 | 0.970 | 1056 | 1361 | 1066 | 1 | 409 |
| adaptive | 0.938 | 0.968 | 525 | 735 | 422 | 1 | 409 |

**Run B.** Final code. 400 questions from 35 train articles used in neither the calibration nor run A.

| method | top 1 | nDCG@10 | p50 ms | p95 ms | mean ms | wrongly refused (of 244) | unanswerable let through (of 156) |
|---|---|---|---|---|---|---|---|
| hybrid | 0.754 | 0.863 | 18 | 23 | 19 | 0 | 156 |
| rerank 20 | 0.898 | 0.932 | 492 | 581 | 486 | 0 | 156 |
| rerank 40 | 0.906 | 0.942 | 996 | 1135 | 986 | 0 | 156 |
| adaptive | 0.898 | 0.932 | 460 | 573 | 367 | 0 | 156 |

**Run C.** SciFact test split, all 300 queries, on a GitHub runner (faster than the local machine, so times
compare only within this table). Every query has an answer.

| method | top 1 | recall@5 | nDCG@10 | p50 ms | p95 ms | mean ms | wrongly refused (of 300) |
|---|---|---|---|---|---|---|---|
| hybrid | 0.597 | 0.774 | 0.718 | 11 | 19 | 12 | 0 |
| rerank 20 | 0.597 | 0.798 | 0.720 | 259 | 293 | 260 | 0 |
| rerank 40 | 0.587 | 0.787 | 0.709 | 512 | 573 | 514 | 0 |
| adaptive | 0.607 | 0.798 | 0.724 | 256 | 295 | 228 | 0 |

Adaptive minus hybrid is +0.006 nDCG@10 (95% interval -0.019 to +0.032), so no real difference. The searches
agree less on scientific claims, so only 16% of queries skipped the full rerank and the mean fell by 12%.
On this data plain hybrid is as good and about 20 times faster. Scores differ slightly from the README's
table, which used 100 candidates per search and 40 passages per query instead of 50 and 20.

Findings from run B:

- Adaptive minus hybrid, top 1: +0.143 (95% interval +0.094 to +0.189).
- Adaptive minus rerank 20: no difference on any answerable question.
- The full rerank was skipped for 31% of questions. Gate decisions equal to rerank 20: all.
- The API reranks 20 passages, `bench/run_bench.py` reranks 40. They are listed separately.
- The handbook benchmark (`bench/handbook_bench.py`) gives the same table before and after.

"Let through" is not "answered wrongly". The model gets those questions and may still refuse. No model was
called in these runs, so the rate of unsupported answers was **not measured**.

### Behaviour checked against a running server

A stand-in replaced the language model. Postgres and Redis caches were both used.

| Check | Result |
|---|---|
| Flag off | `adaptive` gets a 400, `/health` and every response keep their shape, smoke test passes |
| Flag on | existing modes unchanged, smoke test passes, a fifth button appears in the page |
| Reranker files missing | adaptive refuses with `evidence_unchecked`, hybrid still answers |
| 24 searches, 8 at a time | same evidence decision 24 of 24, same passages 23 of 24, 3 used the budget fallback |
| Upload deleted after an answer was cached | next question finds nothing and refuses |

### Limitations and risks

- **The gain depends on the documents.** Mean time fell by 24% on SQuAD and 12% on SciFact, and p95 did not
  improve on either. Where reranking adds nothing, as on SciFact, plain hybrid is the better choice.
- Under load the budget can cut a rerank short, so results can differ between two identical requests.
- The budget is a prediction made before scoring starts. A single slow ONNX call can overrun it.
- Identifier routing was tested on only a handful of questions.
- **Existing gate, fixed afterwards (see below):** on 20 new, informally worded handbook questions the gate at -8 wrongly
  refused 5, in `hybrid_rerank` as well. The published "0 of 32" came from more formal questions. On SQuAD
  the gate stops almost no unanswerable question, because those are written to sound on topic. This belongs
  in phase 3.
- An answer still being written while its document is deleted can be cached afterwards. This was so before,
  and belongs in phase 2.

### Follow-up: wrong refusals

The gate refused when the cross-encoder scored below -8. Now it refuses only if, in addition, no passage
reaches 0.50 cosine similarity. A threshold of 0.55 was chosen on the 76 earlier questions, checked on 45 new
ones, then loosened to 0.50 because a wrong refusal is worse than an extra model call, and checked once more
on 28 questions written after that decision.

| questions | wrongly refused, before | after | unanswerable stopped, before | after |
|---|---|---|---|---|
| first new set (0.55 was tested here, 0.50 chosen after seeing it) | 14 of 30 | 0 of 30 | 10 of 15 | 4 of 15 |
| **second new set, written afterwards** | 13 of 20 | **0 of 20** | 8 of 8 | 4 of 8 |

The cost: more unanswerable questions reach the model. How often it declines them was not measured with
the new rule. To go back, set `MIN_DENSE_SCORE=2`.

### Rollout and rollback

There is no migration. Set `ADAPTIVE_ENABLED=true` on a preview deployment first, watch the
`adaptive route=... evidence=... fallback=...` log lines, and lower `ADAPTIVE_RERANK_BUDGET_MS` only if needed.
To roll back, unset the variable: requests for the mode get a 400, and its cached answers are never read
again and expire within an hour.

### Commands

```bash
make lint && make test
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest -q
make adaptive-bench                                                        # handbook, offline
python -m bench.adaptive_bench --squad path/to/dev-v2.0.json --limit 800   # run A

# run C, needs Hugging Face. Also part of the manual "bench" workflow.
python -m bench.adaptive_bench --scifact
```

## Phase 2: document lifecycle and permissions

| Capability | Before | Now |
|---|---|---|
| Replace a document | delete and upload again | `PUT /documents/{id}`, one transaction, optional `If-Match` |
| Content hash, chunk keys, index version | missing | `documents.content_hash`, `chunks.chunk_key`, `chunks.index_version` |
| Embedding reuse | none | unchanged chunks of the same document |
| Repeated job | re-embedded everything | no change |
| Answer written while its document changes | could be cached and served for an hour | stored under the old revision, never served |
| Cache key | tenant, collection, strategy, mode | also revision, groups, models, thresholds |
| Tenant | from the request body | from the API key when login is on |
| Document permissions | missing | groups, filtered inside each search |

**Evidence.** `tests/test_permissions.py` has 25 tests that run through the real API on Postgres, each on a new
and on a migrated database: two tenants with the same question, people with different groups in all five
modes with both the exact scan and HNSW, revoked keys and groups, a crash in the middle of a replacement, six
replacements at once, and a change during an answer. Removing the permission filter, the revision, the
groups in the cache key or the lock makes tests fail. The version of the app that was live before this change
passes its smoke test on a migrated database.

**Migration.** Run `sql/migrations/003_versions_and_permissions.sql` before deploying. It only adds things and can
run twice. To go back, deploy the previous version and leave the new columns in place. There is no backfill:
documents stored earlier get their keys the next time they are replaced.

**Limitations.** No queue, because uploads finish inside the request. There is no login page, keys are made on the
command line. The page of the demo does not offer replacing a document yet. `POST /ingest` stays an admin tool
for the public collections. With login on, the reader's groups are a snapshot at the start of each request.

## Phase 3: evidence quality and scale

| Asked for | State |
|---|---|
| About 500 reviewed cases | 500 cases. 343 reviewed by SQuAD's crowd workers, 157 only by their author |
| Claim support, page accuracy, refusal precision and recall | measured, `bench/quality_bench.py` and `bench/claims_bench.py` |
| Faithfulness on the new set | **pending**, needs a language model: `python -m bench.quality_bench --answers 100` |
| Flag unsupported claims before sending | `VERIFY_CLAIMS=true`, off by default |
| SciFact, NFCorpus, FiQA | `bench/beir_bench.py`, all three run |
| Fixed, recursive, semantic, parent-child, HNSW settings | all run |
| Query rewriting | built, off by default, effect **pending** (needs a language model) |
| 10, 50, 100 users, warm and cold cache | run on two cores with a stand-in model |
| One million chunks | **not run**. The largest was 71,744 |

A side effect of the load test: adaptive mode now accepts a close meaning as evidence, like the other modes, instead of
refusing when time runs out. Phase 1's tables were made before that change. The handbook table and the refusal
decisions were checked again and match those of rerank 20.

## Phase 4: train and evaluate

Training, leakage checks, export, the second index and the comparison are done, see [embedding-model.md](embedding-model.md).
ColBERT, multimodal search, question splitting and feedback ranking were not built, and the same page says why.

## Next smallest step

Have a second person check the 157 handbook questions in `samples/eval/cases.jsonl`.
