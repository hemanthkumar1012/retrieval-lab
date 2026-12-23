import argparse
import hashlib
import json
import sys
from typing import Iterable

from . import cache
from .chunking import chunk_with_parents
from .config import settings
from .db import close_pool, conn, open_pool
from .embeddings import embed_docs
from .index import index_name
from .parsing import Parsed, ParseError

PREPARATION = "v1"  # raise it when the text given to the embedder is prepared differently


def ingest(docs: Iterable[dict], strategy: str, batch_docs: int = 64) -> int:
    """docs: dicts with id, text and optionally title/source. Returns chunk count."""
    total = 0
    batch = []
    for d in docs:
        batch.append(d)
        if len(batch) >= batch_docs:
            total += _flush(batch, strategy)
            batch = []
    if batch:
        total += _flush(batch, strategy)
    if total:
        # Documents changed, so cached answers may now be stale. Clear them all:
        # the cache is small (at most 2,000 entries) and rebuilds on the next questions.
        cache.clear()
    return total


def _flush(batch: list[dict], strategy: str) -> int:
    rows = []  # (doc_id, idx, text, parent)
    for d in batch:
        body = d["text"]
        if d.get("title"):
            body = f"{d['title']}. {body}"
        for i, (c, parent) in enumerate(chunk_with_parents(body, strategy)):
            rows.append((d["id"], i, c, parent))
    if not rows:
        return 0

    vecs = embed_docs([r[2] for r in rows])
    strategy = index_name(strategy)

    with conn() as c:
        with c.cursor() as cur:
            cur.executemany(
                """INSERT INTO documents (id, title, source) VALUES (%s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, source = EXCLUDED.source""",
                [(d["id"], d.get("title"), d.get("source")) for d in batch],
            )
            ids = [d["id"] for d in batch]
            cur.execute(
                "DELETE FROM chunks WHERE strategy = %s AND doc_id = ANY(%s)", (strategy, ids)
            )
            cur.executemany(
                """INSERT INTO chunks (doc_id, strategy, idx, text, parent, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                [
                    (doc_id, strategy, idx, text, parent, vec)
                    for (doc_id, idx, text, parent), vec in zip(rows, vecs, strict=True)
                ],
            )
        c.commit()
    return len(rows)


class VersionConflict(Exception):
    """Somebody else replaced the document since the caller last looked at it."""


def index_version(strategy: str) -> str:
    """Two embeddings may stand in for each other only if this is equal: same model, same text
    preparation, same chunker."""
    return f"{settings.embed_model}/{PREPARATION}/{strategy}"


def _keys(rows) -> list[str]:
    """A stable name for each chunk, from its text and place. The same text twice gets a counter."""
    seen: dict[str, int] = {}
    out = []
    for _, text, page, section, parent in rows:
        h = hashlib.sha256(f"{page}\x1f{section}\x1f{text}\x1f{parent or ''}".encode()).hexdigest()[:32]
        seen[h] = seen.get(h, 0) + 1
        out.append(f"{h}-{seen[h]}")
    return out


def ingest_sections(
    doc_id: str,
    parsed: Parsed,
    strategy: str,
    collection: str,
    source: str | None = None,
    max_chunks: int | None = None,
    ttl_hours: int | None = None,
    allowed_groups: list[str] | None = None,
    expected_version: int | None = None,
) -> int:
    """Stores or replaces one parsed file. Returns the number of chunks.

    Chunks never cross a page or heading, so each one has a single, exact place to cite. The heading
    is repeated in every chunk of its section: "Carry-over" in front of "Up to five days" is what
    makes that sentence findable.

    A replacement is all or nothing. The slow part, embedding, happens first and touches nothing.
    Then one transaction removes what is gone, adds what is new and leaves unchanged chunks alone, so
    readers see the old version until it commits and the new one from then on. Running the same job
    twice changes nothing. Two jobs for one document queue up on a lock, and `expected_version` makes
    the second one fail instead of undoing the first. Permissions of an existing document are kept.
    """
    rows = []  # (idx, text, page, section, parent)
    for sec in parsed.sections:
        head = f"{sec.heading}\n" if sec.heading else ""
        for piece, parent in chunk_with_parents(sec.text, strategy):
            rows.append((len(rows), head + piece, sec.page, sec.heading, parent and head + parent))
    if max_chunks and len(rows) > max_chunks:
        raise ParseError(f"This document is too long ({len(rows)} passages, the limit is {max_chunks}).")
    keys, version = _keys(rows), index_version(strategy)
    strategy = index_name(strategy)
    content_hash = hashlib.sha256("\n".join([version, parsed.title, *keys]).encode()).hexdigest()

    # embeddings are reused only from this same document
    with conn() as c:
        have = {r[0] for r in c.execute(
            "SELECT chunk_key FROM chunks WHERE doc_id = %s AND strategy = %s AND index_version = %s",
            (doc_id, strategy, version))}
    fresh = [i for i, key in enumerate(keys) if key not in have]
    vecs = dict(zip([keys[i] for i in fresh], embed_docs([rows[i][1] for i in fresh]) if fresh else [],
                    strict=True))

    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (doc_id,))
        cur.execute("SELECT version, content_hash FROM documents WHERE id = %s", (doc_id,))
        old = cur.fetchone()
        if expected_version is not None and (old is None or old[0] != expected_version):
            raise VersionConflict(old[0] if old else None)
        if old and old[1] == content_hash:
            cur.execute("UPDATE documents SET expires_at = now() + make_interval(hours => %s) WHERE id = %s"
                        " AND expires_at IS NOT NULL", (ttl_hours, doc_id))
            return len(rows)
        cur.execute(
            """INSERT INTO documents
                   (id, title, source, collection, pages, expires_at, content_hash, allowed_groups)
               VALUES (%s, %s, %s, %s, %s, now() + make_interval(hours => %s), %s, %s)
               ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, source = EXCLUDED.source,
                   pages = EXCLUDED.pages, expires_at = EXCLUDED.expires_at,
                   content_hash = EXCLUDED.content_hash, version = documents.version + 1""",
            (doc_id, parsed.title, source, collection, parsed.pages, ttl_hours, content_hash, allowed_groups),
        )
        cur.execute(
            """DELETE FROM chunks WHERE doc_id = %s AND strategy = %s
               AND (chunk_key IS NULL OR index_version IS DISTINCT FROM %s OR NOT chunk_key = ANY(%s))""",
            (doc_id, strategy, version, keys))
        # other models' copies of the same chunks would keep the old text. Missing is better than wrong,
        # and `python -m app.index build` adds them again.
        cur.execute(
            """DELETE FROM chunks WHERE doc_id = %s AND strategy <> %s
               AND split_part(strategy, '@', 1) = split_part(%s, '@', 1)""", (doc_id, strategy, strategy))
        cur.execute("SELECT chunk_key FROM chunks WHERE doc_id = %s AND strategy = %s", (doc_id, strategy))
        kept = {r[0] for r in cur.fetchall()}
        missing = [i for i, key in enumerate(keys) if key not in kept]
        if any(keys[i] not in vecs for i in missing):
            # another job removed a chunk between the look and the lock
            late = [i for i in missing if keys[i] not in vecs]
            vecs |= dict(zip([keys[i] for i in late], embed_docs([rows[i][1] for i in late]), strict=True))
        cur.executemany(
            "UPDATE chunks SET idx = %s WHERE doc_id = %s AND strategy = %s AND chunk_key = %s AND idx <> %s",
            [(i, doc_id, strategy, key, i) for i, key in enumerate(keys) if key in kept])
        cur.executemany(
            """INSERT INTO chunks (doc_id, strategy, idx, text, page, section, parent, collection, embedding,
                                   chunk_key, index_version)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            [(doc_id, strategy, *rows[i], collection, vecs[keys[i]], keys[i], version) for i in missing])
    return len(rows)


def _read_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(description="ingest a jsonl file of {id, title?, text}")
    ap.add_argument("path")
    ap.add_argument("--strategy", default="recursive_256")
    args = ap.parse_args()

    open_pool()
    try:
        n = ingest(_read_jsonl(args.path), args.strategy)
        print(f"{n} chunks written with strategy={args.strategy}", file=sys.stderr)
    finally:
        close_pool()


if __name__ == "__main__":
    main()
