import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from .config import settings
from .db import conn
from .embeddings import embed_query, rerank_scores
from .fusion import Hit, rrf
from .index import index_name

DEFAULT_COLLECTION = "scifact"

_COLUMNS = "c.id, c.doc_id, c.text, d.title, c.page, c.section, c.parent"


def _hit(row) -> Hit:
    chunk_id, doc_id, text, title, page, section, parent, score = row
    return Hit(chunk_id, doc_id, text, float(score), title=title, page=page, section=section, parent=parent)


def _visible(column: str, collection: str, groups) -> tuple[str, dict]:
    """SQL that keeps only documents this reader may see, applied inside each search and before any
    ranking or counting. `groups` is None when there are no permissions to check (no login), and then
    the queries stay exactly as they were."""
    if groups is None:
        return "", {}
    return (f""" AND {column} IN (SELECT id FROM documents WHERE collection = %(col)s
                 AND (allowed_groups IS NULL OR allowed_groups && %(groups)s::text[]))""",
            {"groups": list(groups)})


def _with_similarity(rows) -> list[Hit]:
    # kept apart from `score`, which fusion and reranking overwrite
    return [replace(h, similarity=h.score) for h in map(_hit, rows)]


def dense_search(query: str, strategy: str, k: int, collection: str = DEFAULT_COLLECTION) -> list[Hit]:
    return dense_search_vec(embed_query(query), strategy, k, collection)


def _is_small(c, strategy: str, collection: str) -> bool:
    limit = settings.exact_scan_below
    n = c.execute(
        """SELECT count(*) FROM (
               SELECT 1 FROM chunks WHERE collection = %s AND strategy = %s LIMIT %s) t""",
        (collection, strategy, limit),
    ).fetchone()[0]
    return n < limit


def dense_search_vec(qv, strategy: str, k: int, collection: str = DEFAULT_COLLECTION,
                     groups=None) -> list[Hit]:
    """Nearest chunks for one collection and chunking strategy.

    Everything shares one HNSW index. pgvector applies the filter *after* the index scan,
    so by default a query only sees the ~ef_search nearest chunks across every strategy and
    the filter then discards most of them: with six strategies a request for 40 chunks
    returns about 7. Iterative scans (pgvector 0.8+) keep walking the index until enough
    rows survive the filter.

    A small collection skips the index: comparing a few hundred vectors exactly is quicker
    than walking past thousands of rows that belong to someone else, and never misses.

    set_config(..., true) is transaction-local, which also works through a
    transaction pooler, unlike a session-level SET.
    """
    visible, extra = _visible("doc_id", collection, groups)
    params = {"q": qv, "col": collection, "s": strategy, "k": k, **extra}
    with conn() as c:
        if _is_small(c, strategy, collection):
            rows = c.execute(
                f"""WITH own AS MATERIALIZED (
                       SELECT id, embedding <=> %(q)s AS dist FROM chunks
                       WHERE collection = %(col)s AND strategy = %(s)s AND embedding IS NOT NULL{visible}
                   ), best AS (SELECT * FROM own ORDER BY dist LIMIT %(k)s)
                   SELECT {_COLUMNS}, 1 - best.dist
                   FROM best JOIN chunks c ON c.id = best.id JOIN documents d ON d.id = c.doc_id
                   ORDER BY best.dist""",
                params,
            ).fetchall()
            return _with_similarity(rows)

        c.execute(
            "SELECT set_config('hnsw.iterative_scan', 'strict_order', true),"
            " set_config('hnsw.ef_search', %s, true)",
            (str(settings.hnsw_ef_search),),
        )
        rows = c.execute(
            f"""WITH best AS MATERIALIZED (
                   SELECT id, embedding <=> %(q)s AS dist FROM chunks
                   WHERE collection = %(col)s AND strategy = %(s)s{visible}
                   ORDER BY embedding <=> %(q)s LIMIT %(k)s)
               SELECT {_COLUMNS}, 1 - best.dist
               FROM best JOIN chunks c ON c.id = best.id JOIN documents d ON d.id = c.doc_id
               ORDER BY best.dist""",
            params,
        ).fetchall()
    return _with_similarity(rows)


def bm25_search(query: str, strategy: str, k: int, collection: str = DEFAULT_COLLECTION,
                groups=None) -> list[Hit]:
    """Okapi BM25 over the chunk_terms inverted index.

    For every query term: idf(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len)).
    The idf uses the "+ 1" form, so a term found in most chunks scores near zero, never below.
    Counts are per collection: a word that is rare in one set of documents may be common in another.
    They also leave out documents the reader may not see, so scores reveal nothing about those.
    """
    visible, extra = _visible("(SELECT doc_id FROM chunks WHERE chunks.id = chunk_id)", collection, groups)
    with conn() as c:
        rows = c.execute(
            f"""WITH q AS MATERIALIZED (
                   SELECT DISTINCT lexeme AS term FROM unnest(to_tsvector('english', %(q)s))
               ), stats AS MATERIALIZED (
                   SELECT count(*)::float8 AS n, avg(n_terms)::float8 AS avg_len
                   FROM chunk_lengths WHERE collection = %(col)s AND strategy = %(s)s{visible}
               ), postings AS (
                   SELECT t.chunk_id, t.tf, t.chunk_len, count(*) OVER (PARTITION BY t.term) AS df
                   FROM q JOIN chunk_terms t
                     ON t.collection = %(col)s AND t.strategy = %(s)s AND t.term = q.term
                   WHERE true{visible}
               ), best AS (
                   SELECT p.chunk_id,
                          sum(ln(1 + (stats.n - p.df + 0.5) / (p.df + 0.5))
                              * p.tf * (%(k1)s + 1)
                              / (p.tf + %(k1)s * (1 - %(b)s + %(b)s * p.chunk_len / stats.avg_len))) AS score
                   FROM postings p CROSS JOIN stats
                   GROUP BY p.chunk_id ORDER BY score DESC, p.chunk_id LIMIT %(k)s
               )
               SELECT {_COLUMNS}, best.score
               FROM best JOIN chunks c ON c.id = best.chunk_id JOIN documents d ON d.id = c.doc_id
               ORDER BY best.score DESC, c.id""",
            {"q": query, "col": collection, "s": strategy, "k": k,
             "k1": settings.bm25_k1, "b": settings.bm25_b, **extra},
        ).fetchall()
    return [_hit(r) for r in rows]


def ts_rank_search(query: str, strategy: str, k: int, collection: str = DEFAULT_COLLECTION,
                   groups=None) -> list[Hit]:
    visible, extra = _visible("c.doc_id", collection, groups)
    # plainto_tsquery ANDs every term, which kills recall on natural-language
    # questions. Swap the operator to OR and let ts_rank_cd sort it out.
    with conn() as c:
        rows = c.execute(
            f"""WITH q AS (
                   SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tq
               )
               SELECT {_COLUMNS}, ts_rank_cd(c.tsv, q.tq, 32) AS rank
               FROM q, chunks c JOIN documents d ON d.id = c.doc_id
               WHERE c.collection = %(col)s AND c.strategy = %(s)s AND c.tsv @@ q.tq{visible}
               ORDER BY rank DESC, c.id LIMIT %(k)s""",
            {"q": query, "col": collection, "s": strategy, "k": k, **extra},
        ).fetchall()
    return [_hit(r) for r in rows]


def lexical_search(query: str, strategy: str, k: int, collection: str = DEFAULT_COLLECTION,
                   groups=None) -> list[Hit]:
    search = ts_rank_search if settings.lexical_ranker == "ts_rank" else bm25_search
    return search(query, strategy, k, collection, groups)


def rerank(query: str, hits: list[Hit], top_n: int) -> list[Hit]:
    scores = rerank_scores(query, [h.text for h in hits])
    for h, s in zip(hits, scores, strict=True):
        h.score = float(s)
    return sorted(hits, key=lambda h: h.score, reverse=True)[:top_n]


MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def _timed(fn, *args):
    start = time.perf_counter()
    return fn(*args), (time.perf_counter() - start) * 1000


def retrieve(
    query: str,
    strategy: str,
    mode: str = "hybrid_rerank",
    k: int = 5,
    candidates: int = 50,
    rerank_depth: int = 20,
    qvec=None,
    collection: str = DEFAULT_COLLECTION,
    groups=None,
) -> tuple[list[Hit], dict]:
    """Returns (hits, timings_ms). Timings are per stage so the benchmark can
    show where the latency goes. In the hybrid modes the vector and keyword
    searches run at the same time, so "total" is shorter than the stages added up.

    Pass `qvec` when the caller has already embedded the query (the cache lookup
    does), to skip embedding it a second time."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    strategy = index_name(strategy)

    t: dict[str, float] = {}
    t0 = time.perf_counter()

    def lap(name: str, since: float) -> float:
        now = time.perf_counter()
        t[name] = (now - since) * 1000
        return now

    if mode == "dense":
        hits = dense_search_vec(embed_query(query) if qvec is None else qvec, strategy, k, collection, groups)
        lap("dense", t0)
    elif mode == "bm25":
        hits = lexical_search(query, strategy, k, collection, groups)
        lap("lexical", t0)
    else:
        if qvec is None:
            qvec = embed_query(query)
        with ThreadPoolExecutor(max_workers=2) as pool:
            lexical_job = pool.submit(_timed, lexical_search, query, strategy, candidates, collection, groups)
            d, t["dense"] = _timed(dense_search_vec, qvec, strategy, candidates, collection, groups)
            lex, t["lexical"] = lexical_job.result()
        s = time.perf_counter()
        fused = rrf({"dense": d, "lexical": lex}, weights={"lexical": settings.lexical_weight})
        s = lap("fusion", s)
        if mode == "hybrid":
            hits = fused[:k]
        else:
            # the reranker must see at least as many chunks as the caller wants back
            hits = rerank(query, fused[:max(rerank_depth, k)], k)
            lap("rerank", s)

    t["total"] = (time.perf_counter() - t0) * 1000
    return hits, t
