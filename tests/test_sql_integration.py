"""Runs the retrieval SQL against a real Postgres with pgvector.

    TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest tests/test_sql_integration.py

Skipped when TEST_DATABASE_URL is not set. Everything happens in a throwaway schema
(`_t_rl`) that is dropped afterwards; the `public` tables are never touched.

That schema deliberately has only the HNSW index on `chunks` (the btree on `strategy` is
dropped) and sequential scans are switched off, so the planner has no choice but to use
HNSW. On a few hundred rows it would otherwise pick an exact scan and hide the behaviour
this file exists to guard: the per-strategy filter is applied after the HNSW scan.
"""
import math
import os
from pathlib import Path

import pytest

URL = os.getenv("TEST_DATABASE_URL")
if not URL:
    pytest.skip("set TEST_DATABASE_URL to run the SQL integration tests", allow_module_level=True)

np = pytest.importorskip("numpy")
psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")
pytest.importorskip("pgvector")

TEST_SCHEMA = "_t_rl"
SCHEMA_SQL = Path(__file__).resolve().parent.parent / "sql" / "init.sql"
STRATEGIES = ["a", "b", "c"]
PER_STRATEGY = 300

os.environ["DATABASE_URL"] = URL  # before app.db builds its pool

from app import cache_pg  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import close_pool, conn, open_pool, pool  # noqa: E402
from app.explain import explain  # noqa: E402
from app.ratelimit import allow_pg  # noqa: E402
from app.retrieval import bm25_search, dense_search_vec, lexical_search, ts_rank_search  # noqa: E402


@pytest.fixture(scope="module")
def vectors():
    with psycopg.connect(URL, autocommit=True) as c:
        # the extension must exist (in public) before the pool registers the vector type
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute(f"DROP SCHEMA IF EXISTS {TEST_SCHEMA} CASCADE")
        c.execute(f"CREATE SCHEMA {TEST_SCHEMA}")
        c.execute(f"SET search_path = {TEST_SCHEMA}, public")
        c.execute(SCHEMA_SQL.read_text())
        c.execute(f"DROP INDEX {TEST_SCHEMA}.chunks_strategy_idx, {TEST_SCHEMA}.chunks_collection_idx")
    settings.exact_scan_below = 0  # these tests are about the HNSW path; one below covers the other

    # libpq applies PGOPTIONS to every new connection of this process
    # another test module may have loaded the settings first, with a different DATABASE_URL
    settings.database_url = pool.conninfo = URL
    os.environ["PGOPTIONS"] = f"-c search_path={TEST_SCHEMA},public -c enable_seqscan=off"
    open_pool()
    with conn() as c:
        assert c.execute("SELECT current_schema()").fetchone()[0] == TEST_SCHEMA

    rng = np.random.default_rng(0)
    out = {}
    with conn() as c, c.cursor() as cur:
        for s in STRATEGIES:
            v = rng.normal(size=(PER_STRATEGY, 384)).astype("float32")
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            out[s] = v
            cur.executemany(
                "INSERT INTO documents (id) VALUES (%s)",
                [(f"{s}-{i}",) for i in range(PER_STRATEGY)],
            )
            cur.executemany(
                "INSERT INTO chunks (doc_id, strategy, idx, text, embedding) VALUES (%s, %s, 0, %s, %s)",
                [(f"{s}-{i}", s, f"chunk {i}", v[i]) for i in range(PER_STRATEGY)],
            )
        for doc_id, text in [
            ("v1", "Vitamin D supplementation reduces fracture risk in elderly adults"),
            ("v2", "Calcium intake and bone density in postmenopausal women"),
            ("v3", "Statin therapy lowers cardiovascular mortality"),
        ]:
            cur.execute("INSERT INTO documents (id) VALUES (%s)", (doc_id,))
            cur.execute(
                "INSERT INTO chunks (doc_id, strategy, idx, text) VALUES (%s, 'lex', 0, %s)",
                (doc_id, text),
            )
    yield out

    close_pool()
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute(f"DROP SCHEMA IF EXISTS {TEST_SCHEMA} CASCADE")


def test_dense_returns_k_results_when_strategies_share_the_index(vectors):
    # Regression: without iterative scans the strategy filter is applied after the
    # HNSW scan and only a fraction of the requested rows come back.
    hits = dense_search_vec(vectors["a"][7], "a", 100)
    assert len(hits) == 100
    assert all(h.doc_id.startswith("a-") for h in hits)
    assert "a-7" in [h.doc_id for h in hits[:10]]


def test_dense_results_are_ordered_by_similarity(vectors):
    hits = dense_search_vec(vectors["b"][3], "b", 50)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_lexical_matches_natural_language_questions(vectors):
    hits = lexical_search("does vitamin D reduce fracture risk in older people", "lex", 5)
    assert hits and hits[0].doc_id == "v1"


def test_older_keyword_ranking_still_works(vectors):
    hits = ts_rank_search("does vitamin D reduce fracture risk in older people", "lex", 5)
    assert hits and hits[0].doc_id == "v1"


def test_bm25_matches_the_formula(vectors):
    texts = {"b1": "alpha alpha beta", "b2": "alpha gamma gamma gamma delta", "b3": "gamma delta"}
    with conn() as c:
        for doc_id, text in texts.items():
            c.execute("INSERT INTO documents (id, collection) VALUES (%s, 'bm')", (doc_id,))
            c.execute("INSERT INTO chunks (doc_id, strategy, idx, text, collection)"
                      " VALUES (%s, 'x', 0, %s, 'bm')",
                      (doc_id, text))

    k1, b = settings.bm25_k1, settings.bm25_b
    words = {d: t.split() for d, t in texts.items()}
    avg = sum(map(len, words.values())) / 3

    def score(doc, query):
        total = 0.0
        for term in query:
            df = sum(term in w for w in words.values())
            tf = words[doc].count(term)
            idf = math.log(1 + (3 - df + 0.5) / (df + 0.5))
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(words[doc]) / avg))
        return total

    got = {h.doc_id: h.score for h in bm25_search("alpha beta alpha", "x", 5, "bm")}
    assert got.keys() == {"b1", "b2"}
    for doc in got:
        assert got[doc] == pytest.approx(score(doc, ["alpha", "beta"]))

    # the working shown to visitors must add up to the score the search really used
    for h in bm25_search("alpha beta zeta", "x", 5, "bm"):
        why = explain("alpha beta zeta", h.chunk_id, "x", "bm")
        assert why["total"] == pytest.approx(h.score, abs=0.001)
        counts = {w["word"]: w["passages_with_word"] for w in why["words"]}
        assert counts == {"alpha": 2, "beta": 1, "zeta": 0}
        assert why["passages"] == 3 and why["length"] == len(words[h.doc_id])
    assert explain("alpha", h.chunk_id, "x", "another collection") is None

    # deleting a document takes its postings along, so the statistics stay right
    with conn() as c:
        c.execute("DELETE FROM documents WHERE id = 'b2'")
        assert c.execute("SELECT count(*) FROM chunk_lengths WHERE collection = 'bm'").fetchone()[0] == 2
        assert c.execute(
            "SELECT count(*) FROM chunk_terms WHERE collection = 'bm' AND term = 'gamma'").fetchone()[0] == 1


def test_collections_do_not_see_each_other(vectors):
    mine = "ws_" + "a" * 32
    v = vectors["a"][11]
    with conn() as c:
        c.execute("INSERT INTO documents (id, title, collection) VALUES ('m1', 'Mine', %s)", (mine,))
        c.execute(
            """INSERT INTO chunks (doc_id, strategy, idx, text, collection, page, embedding)
               VALUES ('m1', 'a', 0, 'vitamin secret', %s, 4, %s)""", (mine, v))
    try:
        for limit in (0, 2000):  # through the shared HNSW index, then by exact scan
            settings.exact_scan_below = limit
            own = dense_search_vec(v, "a", 5, mine)
            assert [(h.doc_id, h.title, h.page) for h in own] == [("m1", "Mine", 4)]
            assert "m1" not in [h.doc_id for h in dense_search_vec(v, "a", 50)]
        assert [h.doc_id for h in bm25_search("secret", "a", 5, mine)] == ["m1"]
        assert bm25_search("secret", "a", 5) == []
        assert dense_search_vec(v, "a", 5, "ws_" + "b" * 32) == []
    finally:
        settings.exact_scan_below = 0


def test_adaptive_retrieval_against_postgres(vectors, monkeypatch):
    from app import adaptive

    col = "ws_" + "c" * 32
    texts = {"p1": "KS-5003 restart the sync queue", "p2": "KS-5003 never restart the sync queue",
             "p3": "holiday calendar for the office"}
    with conn() as c:
        for i, (doc_id, text) in enumerate(texts.items()):
            c.execute("INSERT INTO documents (id, title, collection) VALUES (%s, %s, %s)",
                      (doc_id, doc_id, col))
            c.execute(
                "INSERT INTO chunks (doc_id, strategy, idx, text, collection, embedding)"
                " VALUES (%s, 'a', 0, %s, %s, %s)", (doc_id, text, col, vectors["a"][i]))
        first = c.execute("SELECT id FROM chunks WHERE doc_id = 'p1'").fetchone()[0]

    # stop words do not count, and neither does another collection's text
    assert adaptive.term_coverage("restart the holiday queue", first, "a", col) == (3, 2)
    assert adaptive.term_coverage("restart the holiday queue", first, "a", "scifact") == (3, 0)
    assert adaptive.term_coverage("the of and", first, "a", col) == (0, 0)
    assert adaptive.term_coverage("restart", None, "a", col) == (1, 0)

    monkeypatch.setattr(adaptive, "rerank_scores", lambda q, ps, batch_size=16: [5.0 for _ in ps])
    r = adaptive.adaptive_retrieve("KS-5003", "a", 5, qvec=vectors["a"][2], collection=col)
    assert (r.decision.route, r.decision.evidence) == ("keywords", "passed")
    # passages that contradict each other are both returned, the model has to see the conflict
    assert {h.doc_id for h in r.hits[:2]} == {"p1", "p2"}
    assert {h.doc_id for h in r.hits} == set(texts)

    empty = adaptive.adaptive_retrieve("KS-5003", "a", 5, qvec=vectors["a"][2], collection="ws_" + "d" * 32)
    assert empty.hits == [] and empty.decision.evidence == "failed"

    # a deleted document is gone from the next search
    with conn() as c:
        c.execute("DELETE FROM documents WHERE id = 'p1'")
    r = adaptive.adaptive_retrieve("KS-5003", "a", 5, qvec=vectors["a"][2], collection=col)
    assert "p1" not in {h.doc_id for h in r.hits}


def test_lexical_stopword_only_query_returns_nothing(vectors):
    assert lexical_search("is it the", "lex", 5) == []


def test_postgres_cache_hit_miss_and_scope(vectors):
    cache_pg.clear()
    q = vectors["a"][0]
    assert cache_pg.lookup(q, "recursive_256", "hybrid") is None

    cache_pg.store("what is x", q, "recursive_256", "hybrid", {"answer": "x", "sources": []})
    hit = cache_pg.lookup(q, "recursive_256", "hybrid")
    assert hit and hit["answer"] == "x" and hit["cache_similarity"] > 0.99

    # another retrieval configuration, or an unrelated question, must not hit
    assert cache_pg.lookup(q, "recursive_256", "dense") is None
    assert cache_pg.lookup(vectors["b"][1], "recursive_256", "hybrid") is None

    # storing the same question again replaces it instead of piling up
    cache_pg.store("what is x", q, "recursive_256", "hybrid", {"answer": "y", "sources": []})
    assert cache_pg.lookup(q, "recursive_256", "hybrid")["answer"] == "y"
    assert cache_pg.clear() == 1


def test_postgres_cache_never_crosses_tenants(vectors):
    cache_pg.clear()
    q = vectors["a"][0]
    cache_pg.store("what is x", q, "recursive_256", "hybrid", {"answer": "acme only", "sources": []},
                   tenant="acme")

    assert cache_pg.lookup(q, "recursive_256", "hybrid", tenant="acme")["answer"] == "acme only"
    assert cache_pg.lookup(q, "recursive_256", "hybrid", tenant="globex") is None
    assert cache_pg.lookup(q, "recursive_256", "hybrid") is None  # default tenant "public"
    assert cache_pg.clear() == 1


def test_postgres_cache_keeps_collections_apart(vectors):
    cache_pg.clear()
    q = vectors["a"][0]
    for name in ("ws_1", "ws_10"):
        cache_pg.store("x", q, "recursive_256", "hybrid", {"answer": name, "sources": []}, collection=name)
    assert cache_pg.lookup(q, "recursive_256", "hybrid") is None
    assert cache_pg.clear_collection("ws_1") == 1
    assert cache_pg.lookup(q, "recursive_256", "hybrid", collection="ws_1") is None
    assert cache_pg.lookup(q, "recursive_256", "hybrid", collection="ws_10")["answer"] == "ws_10"
    assert cache_pg.clear() == 1


def test_postgres_rate_limiter(vectors):
    results = [allow_pg("rl:test-ip", 3, now=1000) for _ in range(5)]
    assert results == [True, True, True, False, False]
    assert allow_pg("rl:other-ip", 3, now=1000)  # keys are independent
    assert allow_pg("rl:test-ip", 3, now=1060)  # the next window starts fresh
