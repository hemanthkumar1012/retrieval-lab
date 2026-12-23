"""Visitor uploads: private workspaces that delete themselves.

There is no login. The first upload creates a workspace with a random 128-bit id, which works like
a password: whoever has it can search, list and delete those documents, and nobody else can. The
page keeps it in the browser and sends it in a header, never in a link. Rows expire after
WORKSPACE_TTL_HOURS. They are removed the next time anybody opens the page or uses a workspace, and
always before a workspace is read, so an expired document can never be searched.
"""

import hashlib
import json
import re
import secrets

from . import cache
from .config import settings
from .db import conn
from .ingest import ingest_sections
from .parsing import ParseError, parse

PUBLIC_COLLECTIONS = ("scifact", "handbook")
_WORKSPACE = re.compile(r"ws_[0-9a-f]{32}")


def new_workspace() -> str:
    return "ws_" + secrets.token_hex(16)


def is_workspace(name: str) -> bool:
    return bool(_WORKSPACE.fullmatch(name))


def is_searchable(name: str) -> bool:
    return name in PUBLIC_COLLECTIONS or is_workspace(name)


def purge_expired() -> int:
    with conn() as c:
        return c.execute("DELETE FROM documents WHERE expires_at < now()").rowcount


def _limits(collection: str, doc_id: str):
    tenant = not is_workspace(collection)
    keep = settings.max_tenant_docs if tenant else settings.max_workspace_docs
    with conn() as c:
        others = c.execute(
            "SELECT count(*) FROM documents WHERE collection = %s AND id <> %s", (collection, doc_id)
        ).fetchone()[0]
        private = 0 if tenant else c.execute(
            "SELECT count(*) FROM chunk_lengths WHERE collection LIKE 'ws\\_%%'"
        ).fetchone()[0]
    if others >= keep:
        raise ParseError(f"You can keep {keep} documents. Delete one first.")
    if private >= settings.max_private_chunks:
        raise ParseError("The demo is full of uploads right now. Try again tomorrow.")


def _store(collection: str, doc_id: str, filename: str, data: bytes, source: str | None,
           allowed_groups: list[str] | None = None, expected_version: int | None = None) -> dict:
    purge_expired()
    parsed = parse(filename, data, settings.max_upload_pages)
    _limits(collection, doc_id)
    ttl = settings.workspace_ttl_hours if is_workspace(collection) else None
    chunks = ingest_sections(
        doc_id, parsed, settings.default_strategy, collection, source=source or filename,
        max_chunks=settings.max_upload_chunks, ttl_hours=ttl, allowed_groups=allowed_groups,
        expected_version=expected_version,
    )
    # the new corpus revision already hides old answers, this only frees their space
    cache.clear_collection(collection)
    return {"workspace": collection, "id": doc_id, "title": parsed.title, "pages": parsed.pages,
            "chunks": chunks, "expires_in_hours": ttl}


def add_document(workspace: str, filename: str, data: bytes, source: str | None = None,
                 allowed_groups: list[str] | None = None) -> dict:
    # The id comes from the content, so uploading a file twice keeps one copy. If the document with that
    # id has since been replaced or shared with other people, this upload is a separate document.
    doc_id = f"{workspace}:{hashlib.sha256(data).hexdigest()[:12]}"
    with conn() as c:
        old = c.execute("SELECT version, allowed_groups FROM documents WHERE id = %s", (doc_id,)).fetchone()
    if old and (old[0] > 1 or old[1] != allowed_groups):
        doc_id += "-" + secrets.token_hex(4)
    return _store(workspace, doc_id, filename, data, source, allowed_groups)


def replace_document(workspace: str, doc_id: str, filename: str, data: bytes, groups=None,
                     expected_version: int | None = None) -> dict | None:
    """A new version of an existing document, under the same id. None when there is no such document
    here, or when this reader may not see it."""
    if not _can_see(workspace, doc_id, groups):
        return None
    return _store(workspace, doc_id, filename, data, None, expected_version=expected_version)


_SEEN = "(%(g)s::text[] IS NULL OR allowed_groups IS NULL OR allowed_groups && %(g)s::text[])"


def _can_see(collection: str, doc_id: str, groups) -> bool:
    with conn() as c:
        return c.execute(
            f"SELECT 1 FROM documents WHERE id = %(id)s AND collection = %(col)s AND {_SEEN}",
            {"id": doc_id, "col": collection, "g": None if groups is None else list(groups)},
        ).fetchone() is not None


def list_documents(collection: str, groups=None) -> list[dict]:
    purge_expired()
    with conn() as c:
        rows = c.execute(
            f"""SELECT d.id, d.title, d.source, d.pages, d.expires_at, d.version, d.allowed_groups,
                      (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id)
               FROM documents d WHERE d.collection = %(col)s AND {_SEEN} ORDER BY d.created_at, d.id""",
            {"col": collection, "g": None if groups is None else list(groups)},
        ).fetchall()
    out = [{"id": r[0], "title": r[1], "source": r[2], "pages": r[3], "chunks": r[7], "version": r[5],
            "expires_at": r[4].isoformat() if r[4] else None} for r in rows]
    if groups is not None:
        for d, r in zip(out, rows, strict=True):
            d["allowed_groups"] = r[6]
    return out


def set_access(collection: str, doc_id: str, groups, allowed: list[str] | None) -> bool:
    """Shares a document with some groups, or with the whole tenant (None)."""
    with conn() as c:
        changed = c.execute(
            f"""UPDATE documents SET allowed_groups = %(new)s
                WHERE id = %(id)s AND collection = %(col)s AND {_SEEN}""",
            {"new": allowed, "id": doc_id, "col": collection,
             "g": None if groups is None else list(groups)},
        ).rowcount
    if changed:
        cache.clear_collection(collection)
    return bool(changed)


def delete_document(workspace: str, doc_id: str, groups=None) -> bool:
    with conn() as c:
        gone = c.execute(
            f"DELETE FROM documents WHERE id = %(id)s AND collection = %(col)s AND {_SEEN}",
            {"id": doc_id, "col": workspace, "g": None if groups is None else list(groups)},
        ).rowcount
    if gone:
        cache.clear_collection(workspace)
    return bool(gone)


def answer_version(collection: str, groups=None) -> str:
    """What an answer built now depends on, for the cache scope: the corpus revision, the reader's
    permissions, the models and the settings that choose passages. Read it before searching. If the
    documents change while the answer is being written, it is then filed under the old revision."""
    with conn() as c:
        row = c.execute(
            "SELECT revision FROM corpus_revisions WHERE collection = %s", (collection,)
        ).fetchone()
    parts = [None if groups is None else sorted(groups), settings.embed_model, settings.llm_model,
             settings.lexical_ranker, settings.lexical_weight,
             settings.min_rerank_score, settings.min_dense_score]
    digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]
    return f"{row[0] if row else 0}-{digest}"
