"""Adaptive retrieval: rerank only when the cheap searches do not already agree. Off by default.

Vector and keyword search always run, because they are fast and their results are the signals. A
fixed set of rules (`choose_route`) then picks one of three ways to order the passages:

    keywords   the question names an identifier such as KS-5003 and the best keyword match contains it
    hybrid     both searches put the same passage first, and it covers the words of the question
    rerank     anything else, including questions of one or two words

Raw scores from different searches are never compared with each other. Rules use only what one list
says about itself or whether two lists agree on a rank.

Skipping the reranker must not skip the question "do these passages say anything about this?". /ask
accepts two kinds of evidence, a cross-encoder score or a close meaning (app/evidence.py). The second is
known from the vector search. When it is missing, a route that skips the rerank still scores its first
few passages (the probe). The probe may only say yes: a low one leads to the full rerank, which decides
exactly as the hybrid_rerank mode does. When neither score can be had the evidence is "unchecked", and
/ask refuses.
"""

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

from .config import settings
from .db import conn
from .embeddings import embed_query, rerank_scores
from .evidence import is_near, is_relevant
from .fusion import Hit, rrf
from .index import index_name
from .retrieval import DEFAULT_COLLECTION, dense_search_vec, lexical_search

log = logging.getLogger("uvicorn.error")

MODE = "adaptive"

# letters, an optional separator and three or more digits: KS-5003, FP204, ISO-27001. Shorter ones
# (P1, IL-6, CD4) are ordinary vocabulary in many fields.
_IDENTIFIER = re.compile(r"(?<![\w-])[A-Za-z]{1,8}[-_]?\d{3,}[A-Za-z0-9]*(?![\w-])")


@dataclass(frozen=True)
class Signals:
    """Everything the router may look at."""
    identifiers: int = 0            # identifiers in the question
    identifier_match: bool = False  # the first keyword result contains all of them
    terms: int = 0                  # words in the question after stemming and stop words
    coverage: float = 0.0           # share of those words in the first keyword result
    agree: bool = False             # both searches rank the same passage first


@dataclass(frozen=True)
class Decision:
    """Safe to log and return: never contains text from the question or the documents."""
    route: str
    reason: str
    evidence: str                   # passed, failed or unchecked
    fallback: str | None = None     # low_probe, budget or reranker_unavailable
    reranked: int = 0               # passages the cross-encoder read


@dataclass
class Result:
    hits: list[Hit]
    timings: dict[str, float]
    decision: Decision
    signals: Signals = field(default_factory=Signals)


def identifiers(query: str) -> list[str]:
    return [m.group().lower() for m in _IDENTIFIER.finditer(query)]


def _contains(text: str, identifier: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(identifier)}(?![\w-])", text.lower()) is not None


def read_signals(query: str, dense: list[Hit], lexical: list[Hit], terms: int, matched: int) -> Signals:
    ids = identifiers(query)
    return Signals(
        identifiers=len(ids),
        identifier_match=bool(ids and lexical and all(_contains(lexical[0].text, i) for i in ids)),
        terms=terms,
        coverage=matched / terms if terms else 0.0,
        agree=bool(dense and lexical and dense[0].chunk_id == lexical[0].chunk_id),
    )


def choose_route(s: Signals) -> tuple[str, str]:
    """(route, reason). Pure and deterministic, the first matching rule wins."""
    if s.identifiers:
        return ("keywords", "identifier") if s.identifier_match else ("rerank", "identifier_not_found")
    if s.terms <= settings.adaptive_short_query_terms:
        return "rerank", "short_query"
    if s.agree and s.coverage >= settings.adaptive_min_coverage:
        return "hybrid", "agreement"
    return "rerank", "low_coverage" if s.agree else "disagreement"


def term_coverage(query: str, chunk_id: int | None, strategy: str, collection: str) -> tuple[int, int]:
    """(terms in the question, how many of them the chunk contains), using the BM25 index."""
    with conn() as c:
        return c.execute(
            """SELECT count(*), count(t.term)
               FROM (SELECT DISTINCT lexeme AS term FROM unnest(to_tsvector('english', %s))) q
               LEFT JOIN chunk_terms t ON t.collection = %s AND t.strategy = %s
                                      AND t.term = q.term AND t.chunk_id = %s""",
            (query, collection, strategy, chunk_id),
        ).fetchone()


def search_both(query: str, strategy: str, candidates: int, qvec, collection: str, groups=None):
    """Both searches at once, as in the hybrid mode: (dense, lexical, terms, matched, timings)."""
    def keywords():
        start = time.perf_counter()
        hits = lexical_search(query, strategy, candidates, collection, groups)
        counts = term_coverage(query, hits[0].chunk_id if hits else None, strategy, collection)
        return hits, counts, (time.perf_counter() - start) * 1000

    if qvec is None:
        qvec = embed_query(query)
    with ThreadPoolExecutor(max_workers=2) as pool:
        job = pool.submit(keywords)
        start = time.perf_counter()
        dense = dense_search_vec(qvec, strategy, candidates, collection, groups)
        dense_ms = (time.perf_counter() - start) * 1000
        lexical, (terms, matched), lexical_ms = job.result()
    return dense, lexical, terms, matched, {"dense": dense_ms, "lexical": lexical_ms}


# Milliseconds the cross-encoder last needed per passage in this process, to predict whether a full
# rerank fits the budget. None until the first call. When it says "too slow", the probe measures
# again, so one slow moment cannot switch reranking off for good.
_ms_per_passage: float | None = None


def _score(query: str, hits: list[Hit]) -> list[Hit]:
    global _ms_per_passage
    start = time.perf_counter()
    scores = rerank_scores(query, [h.text for h in hits])
    _ms_per_passage = (time.perf_counter() - start) * 1000 / len(hits)
    scored = [replace(h, score=float(s)) for h, s in zip(hits, scores, strict=True)]
    return sorted(scored, key=lambda h: h.score, reverse=True)


def order_and_check(query: str, route: str, reason: str, ordered: list[Hit], pool: list[Hit],
                    k: int) -> tuple[list[Hit], Decision]:
    """Applies the route and settles the evidence. `ordered` is the route's own order, `pool` the
    fused list the full rerank reads, the same one hybrid_rerank uses."""
    threshold = settings.min_rerank_score
    budget = settings.adaptive_rerank_budget_ms
    if not ordered:
        return [], Decision(route, "no_candidates", "failed")

    start = time.perf_counter()
    fallback, probed = None, 0
    # Either score is evidence (app/evidence.py). When a passage is close in meaning, the question is
    # settled, and running out of time for the reranker costs order, not the answer.
    ok = is_near(ordered[:k])
    if ok and route != "rerank":
        return ordered[:k], Decision(route, reason, "passed")
    try:
        # a question that is going to be reranked needs the probe only to learn this machine's speed
        known_to_fit = _ms_per_passage is not None and (
            budget <= 0 or _ms_per_passage * len(pool) <= budget)
        if route != "rerank" or not known_to_fit:
            probe = ordered[:settings.adaptive_probe_depth]
            probed = len(probe)
            # Scores of the int8 model move with the batch (by up to 0.7 when measured), so the probe
            # has to clear the threshold by more than that before it counts as a yes.
            ok = _score(query, probe)[0].score >= threshold + settings.adaptive_probe_margin or ok
        if route != "rerank":
            if ok:
                return ordered[:k], Decision(route, reason, "passed", None, probed)
            fallback = "low_probe"

        # Longer batches cost more per passage, because everything is padded to the longest one
        left = budget - (time.perf_counter() - start) * 1000
        per_passage = max(_ms_per_passage * (1.5 if probed else 1.0), 1e-6)
        fits = len(pool) if budget <= 0 else int(left / per_passage)
        read = pool[:max(fits, 0)]
        if len(read) < len(pool) and len(read) <= probed:
            evidence = "passed" if ok else "unchecked"
            return ordered[:k], Decision(route, reason, evidence, "budget", probed)
        scored = _score(query, read)
    except Exception as e:  # missing model file, bad input shape, out of memory: all mean no score
        log.warning("adaptive: reranker failed (%s)", type(e).__name__)
        return ordered[:k], Decision(route, reason, "passed" if ok else "unchecked", "reranker_unavailable")

    complete = len(read) == len(pool)
    if not complete:
        fallback = "budget"
    hits = (scored + pool[len(read):])[:k]
    evidence = "passed" if is_relevant(scored[:k]) else "failed" if complete else "unchecked"
    return hits, Decision("rerank", reason, evidence, fallback, len(read))


def adaptive_retrieve(query: str, strategy: str, k: int = 5, candidates: int = 50, qvec=None,
                      collection: str = DEFAULT_COLLECTION, groups=None) -> Result:
    t0 = time.perf_counter()
    strategy = index_name(strategy)
    dense, lexical, terms, matched, t = search_both(query, strategy, candidates, qvec, collection, groups)

    s = time.perf_counter()
    fused = rrf({"dense": dense, "lexical": lexical}, weights={"lexical": settings.lexical_weight})
    signals = read_signals(query, dense, lexical, terms, matched)
    route, reason = choose_route(signals)
    pool = fused[:max(settings.adaptive_rerank_depth, k)]
    if route == "keywords":
        # keyword order first, then whatever only the vector search found
        by_id = {h.chunk_id: h for h in fused}
        seen = [h.chunk_id for h in lexical]
        ordered = [by_id[i] for i in seen] + [h for h in fused if h.chunk_id not in set(seen)]
    else:
        ordered = fused
    t["fusion"] = (time.perf_counter() - s) * 1000

    s = time.perf_counter()
    hits, decision = order_and_check(query, route, reason, ordered, pool, k)
    t["rerank"] = (time.perf_counter() - s) * 1000
    t["total"] = (time.perf_counter() - t0) * 1000
    log.info("adaptive route=%s reason=%s evidence=%s fallback=%s reranked=%d total_ms=%.0f",
             decision.route, decision.reason, decision.evidence, decision.fallback, decision.reranked,
             t["total"])
    return Result(hits, t, decision, signals)


def cache_mode() -> str:
    """The mode part of the cache scope. A changed rule or threshold gets a new scope, so answers
    built under the old settings are not served. They expire with the cache TTL."""
    parts = {name: value for name, value in settings.model_dump().items() if name.startswith("adaptive_")}
    parts["gate"] = [settings.min_rerank_score, settings.min_dense_score]
    parts["lexical"] = [settings.lexical_ranker, settings.lexical_weight]
    return f"{MODE}-{hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:8]}"
