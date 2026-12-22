"""Visitor uploads: private workspaces that delete themselves.

There is no login. The first upload creates a workspace with a random 128-bit id, which works like
a password: whoever has it can search, list and delete those documents, and nobody else can. The
page keeps it in the browser and sends it in a header, never in a link. Rows expire after
WORKSPACE_TTL_HOURS. They are removed the next time anybody opens the page or uses a workspace, and
always before a workspace is read, so an expired document can never be searched.
"""

import hashlib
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


def add_document(workspace: str, filename: str, data: bytes, source: str | None = None) -> dict:
    purge_expired()
    parsed = parse(filename, data, settings.max_upload_pages)
    doc_id = f"{workspace}:{hashlib.sha256(data).hexdigest()[:12]}"

    with conn() as c:
        others = c.execute(
            "SELECT count(*) FROM documents WHERE collection = %s AND id <> %s", (workspace, doc_id)
        ).fetchone()[0]
        private = c.execute(
            "SELECT count(*) FROM chunk_lengths WHERE collection LIKE 'ws\\_%%'"
        ).fetchone()[0]
    if others >= settings.max_workspace_docs:
        raise ParseError(f"You can keep {settings.max_workspace_docs} documents. Delete one first.")
    if private >= settings.max_private_chunks:
        raise ParseError("The demo is full of uploads right now. Try again tomorrow.")

    chunks = ingest_sections(
        doc_id, parsed, settings.default_strategy, workspace, source=source or filename,
        max_chunks=settings.max_upload_chunks, ttl_hours=settings.workspace_ttl_hours,
    )
    cache.clear_collection(workspace)
    return {"workspace": workspace, "id": doc_id, "title": parsed.title, "pages": parsed.pages,
            "chunks": chunks, "expires_in_hours": settings.workspace_ttl_hours}


def list_documents(collection: str) -> list[dict]:
    purge_expired()
    with conn() as c:
        rows = c.execute(
            """SELECT d.id, d.title, d.source, d.pages, d.expires_at, count(c.id)
               FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id
               WHERE d.collection = %s GROUP BY d.id ORDER BY d.created_at, d.id""",
            (collection,),
        ).fetchall()
    return [{"id": r[0], "title": r[1], "source": r[2], "pages": r[3],
             "expires_at": r[4].isoformat() if r[4] else None, "chunks": r[5]} for r in rows]


def delete_document(workspace: str, doc_id: str) -> bool:
    with conn() as c:
        gone = c.execute(
            "DELETE FROM documents WHERE id = %s AND collection = %s", (doc_id, workspace)
        ).rowcount
    if gone:
        cache.clear_collection(workspace)  # cached answers may quote the deleted text
    return bool(gone)
