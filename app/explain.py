"""Why did the keyword search give this passage its score? The BM25 sum, one row per question word.

The search does this arithmetic inside Postgres (app/retrieval.py). Here the counts are read and the same
formula is written out in Python, so every step can be shown. A test checks that both give the same number.
"""
import math

from .config import settings
from .db import conn
from .fusion import RRF_K
from .index import index_name
from .retrieval import _visible


def idf(n: int, df: int) -> float:
    """How rare a word is: `df` of the `n` passages contain it."""
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def word_score(tf: int, df: int, n: int, length: int, avg_length: float) -> float:
    """Rare words count more, repeats count less and less, and long passages are held back a little."""
    k1, b = settings.bm25_k1, settings.bm25_b
    return idf(n, df) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))


def explain(query: str, chunk_id: int, strategy: str, collection: str, groups=None) -> dict | None:
    """None when there is no such passage, or this reader may not see it."""
    visible, extra = _visible("(SELECT doc_id FROM chunks WHERE chunks.id = chunk_id)", collection, groups)
    params = {"q": query, "id": chunk_id, "col": collection, "s": index_name(strategy), **extra}
    scope = f"collection = %(col)s AND strategy = %(s)s{visible}"
    with conn() as c:
        passage = c.execute(
            f"SELECT n_terms FROM chunk_lengths WHERE chunk_id = %(id)s AND {scope}", params).fetchone()
        if passage is None:
            return None
        n, avg_length = c.execute(
            f"SELECT count(*), avg(n_terms)::float8 FROM chunk_lengths WHERE {scope}", params).fetchone()
        rows = c.execute(
            f"""WITH q AS (SELECT DISTINCT lexeme AS term FROM unnest(to_tsvector('english', %(q)s))),
                     words AS (SELECT lexeme AS term, min(token) AS word
                               FROM ts_debug('english', %(q)s), unnest(lexemes) AS lexeme GROUP BY 1)
                SELECT coalesce(words.word, q.term),
                       (SELECT count(*) FROM chunk_terms WHERE term = q.term AND {scope}),
                       coalesce((SELECT tf FROM chunk_terms
                                 WHERE term = q.term AND chunk_id = %(id)s AND {scope}), 0)
                FROM q LEFT JOIN words USING (term)""", params).fetchall()
    length = passage[0]
    words = [{"word": word, "in_passage": tf, "passages_with_word": df, "rarity": round(idf(n, df), 3),
              "score": round(word_score(tf, df, n, length, avg_length), 4) if tf else 0.0}
             for word, df, tf in rows]
    words.sort(key=lambda w: (-w["score"], w["word"]))
    return {"words": words, "total": round(sum(w["score"] for w in words), 3), "passages": n,
            "length": length, "average_length": round(avg_length, 1), "rrf_k": RRF_K}
