"""One index per embedding model, side by side in the same tables.

Vectors from two models cannot be compared, so a second model needs its own rows. They are stored under
the chunking strategy plus the model name ("recursive_256@bge-small-scifact"). The default model keeps
the plain name, which is what every existing database has.

Trying a new model, and going back:

    python -m app.index build bge-small-scifact     # copies the chunks, embeds them with the new model
    EMBED_MODEL=bge-small-scifact                   # query model and index switch together
    EMBED_MODEL=                                    # back to the old one, its index was never touched
    python -m app.index drop bge-small-scifact

MIN_DENSE_SCORE was chosen for the default model. Another model spreads its scores differently, so
check it again (python -m bench.quality_bench) before switching.
"""

import argparse
import sys

from .config import settings
from .db import close_pool, conn, open_pool

DEFAULT_MODEL = type(settings).model_fields["embed_model"].default


def index_name(strategy: str) -> str:
    if settings.embed_model == DEFAULT_MODEL:
        return strategy
    return f"{strategy}@{settings.embed_model}"


def build(model: str, strategy: str, batch: int = 64) -> int:
    """Embeds the chunks of the default index again. Can be stopped and started: whole documents are
    committed together and finished ones are skipped."""
    if model == DEFAULT_MODEL:
        raise ValueError(f"{model} is the default model, its index already exists")
    before, settings.embed_model = settings.embed_model, model
    try:
        return _copy(model, strategy, index_name(strategy), batch)
    finally:
        settings.embed_model = before


def _copy(model: str, strategy: str, target: str, batch: int) -> int:
    from .embeddings import embed_docs

    total = 0
    while True:
        with conn() as c:
            docs = [r[0] for r in c.execute(
                """SELECT d.id FROM documents d
                   WHERE EXISTS (SELECT 1 FROM chunks WHERE doc_id = d.id AND strategy = %s)
                     AND NOT EXISTS (SELECT 1 FROM chunks WHERE doc_id = d.id AND strategy = %s)
                   ORDER BY d.id LIMIT %s""", (strategy, target, batch))]
            rows = c.execute(
                """SELECT doc_id, idx, text, page, section, parent, collection, chunk_key FROM chunks
                   WHERE strategy = %s AND doc_id = ANY(%s) ORDER BY doc_id, idx""",
                (strategy, docs)).fetchall()
        if not docs:
            return total
        vecs = embed_docs([r[2] for r in rows])
        with conn() as c, c.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (doc_id, idx, text, page, section, parent, collection, chunk_key,
                                       strategy, index_version, embedding)
                   SELECT %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                   WHERE EXISTS (SELECT 1 FROM documents WHERE id = %s)""",  # deleted in the meantime
                [(*r, target, f"{model}/copy/{strategy}", v, r[0]) for r, v in zip(rows, vecs, strict=True)])
        total += len(rows)
        print(f"{total} chunks", file=sys.stderr, flush=True)


def drop(model: str) -> int:
    if model in (DEFAULT_MODEL, settings.embed_model):
        raise ValueError("this index is in use")
    with conn() as c:
        return c.execute("DELETE FROM chunks WHERE split_part(strategy, '@', 2) = %s", (model,)).rowcount


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "drop"])
    ap.add_argument("model")
    ap.add_argument("--strategy", default=settings.default_strategy)
    args = ap.parse_args()
    open_pool()
    try:
        n = build(args.model, args.strategy) if args.command == "build" else drop(args.model)
        print(f"{n} chunks {'added' if args.command == 'build' else 'removed'}")
    except ValueError as e:
        ap.error(str(e))
    finally:
        close_pool()


if __name__ == "__main__":
    main()
