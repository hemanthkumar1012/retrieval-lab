import asyncio
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import adaptive, auth, cache, documents
from .adaptive import adaptive_retrieve
from .auth import Access
from .cache_scope import DEFAULT_TENANT, TENANT_PATTERN
from .chunking import STRATEGIES
from .config import settings
from .db import close_pool, conn, open_pool
from .embeddings import embed_query
from .explain import explain
from .fetch import fetch_page
from .ingest import VersionConflict, ingest
from .llm import (
    NOT_FOUND,
    LLMError,
    build_messages,
    has_evidence,
    is_refusal,
    public_error,
    stream_completion,
)
from .parsing import ParseError
from .retrieval import DEFAULT_COLLECTION, MODES, retrieve
from .rewrite import reword
from .verify import annotate, check
from .web import web_search

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not settings.admin_token:
        log.warning("ADMIN_TOKEN is not set: /ingest and DELETE /cache are open to anyone")
    open_pool()
    # load models now so the first request doesn't pay for it
    await run_in_threadpool(embed_query, "warmup")
    yield
    close_pool()


app = FastAPI(title="retrieval-lab", lifespan=lifespan)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )


def require_admin(x_admin_token: str | None = Header(default=None)):
    """Guards the endpoints that write. Open when ADMIN_TOKEN is unset (local dev)."""
    if not settings.admin_token:
        return
    if not x_admin_token or not hmac.compare_digest(x_admin_token, settings.admin_token):
        raise HTTPException(401, "missing or wrong X-Admin-Token header")


def rate_limit(request: Request):
    """Per-IP limit on the endpoints that cost CPU or LLM tokens."""
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return
    ip = request.client.host if request.client else "unknown"
    if not cache.rate_limit_allow(f"rl:{ip}", limit):
        raise HTTPException(429, "rate limit exceeded, try again in a minute")


def upload_limit(request: Request):
    """Uploads cost far more CPU than a search, so they get their own, lower limit."""
    if not settings.uploads_enabled:
        raise HTTPException(403, "uploads are switched off on this server")
    limit = settings.uploads_per_minute
    ip = request.client.host if request.client else "unknown"
    if limit > 0 and not cache.rate_limit_allow(f"up:{ip}", limit):
        raise HTTPException(429, "too many uploads, try again in a minute")


def reader(authorization: str | None = Header(default=None)) -> Access:
    who = auth.identify(authorization)
    if who is None:
        raise HTTPException(401, "unknown or revoked API key", {"WWW-Authenticate": "Bearer"})
    return who


def workspace_header(
    x_workspace: str | None = Header(default=None), who: Access = Depends(reader)
) -> str | None:
    """The collection this request may write to: its tenant's when login is on, else its workspace."""
    if settings.auth_enabled:
        if who.collection is None:
            raise HTTPException(401, "an API key is required", {"WWW-Authenticate": "Bearer"})
        return who.collection
    if x_workspace is not None and not documents.is_workspace(x_workspace):
        raise HTTPException(400, "X-Workspace is not a workspace id")
    return x_workspace


class Doc(BaseModel):
    id: str
    text: str
    title: str | None = None
    source: str | None = None


class IngestRequest(BaseModel):
    docs: list[Doc]
    strategy: str = settings.default_strategy


class PageRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(5, ge=1, le=20)
    mode: str = "hybrid_rerank"
    strategy: str = settings.default_strategy
    # "scifact", "handbook", or the workspace id returned by an upload
    collection: str = DEFAULT_COLLECTION
    use_cache: bool = True
    web: bool = False
    # cached answers are never shared across tenants (see cache_scope.py)
    tenant: str = Field(DEFAULT_TENANT, pattern=TENANT_PATTERN)


class ExplainRequest(QueryRequest):
    chunk_id: int = Field(ge=1, le=2**63 - 1)


class AccessRequest(BaseModel):
    # None shares the document with everyone in the tenant
    groups: list[str] | None = Field(None, max_length=50)


def _groups(groups: list[str] | None, who: Access) -> list[str] | None:
    """Groups for a document. People can only share with groups they are in, or they could lock
    themselves out or push documents at others."""
    if groups is None:
        return None
    if not settings.auth_enabled:
        raise HTTPException(400, "groups need AUTH_ENABLED")
    try:
        wanted = auth.clean_groups(groups)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    if not wanted or not set(wanted) <= set(who.groups or ()):
        raise HTTPException(403, "you can only share with groups you belong to")
    return wanted


def _check(req: QueryRequest, who: Access):
    modes = (*MODES, adaptive.MODE) if settings.adaptive_enabled else MODES
    if req.mode not in modes:
        raise HTTPException(400, f"mode must be one of {modes}")
    if req.strategy not in STRATEGIES:
        raise HTTPException(400, f"strategy must be one of {sorted(STRATEGIES)}")
    if settings.auth_enabled:
        # the key decides the tenant. The same answer for "not yours" and "does not exist"
        if not who.may_search(req.collection, documents.PUBLIC_COLLECTIONS):
            raise HTTPException(403, "this collection is not available to you")
        if req.tenant not in (DEFAULT_TENANT, who.tenant):
            raise HTTPException(403, "the tenant comes from the API key")
    elif not documents.is_searchable(req.collection):
        raise HTTPException(400, "unknown collection")
    if documents.is_workspace(req.collection):
        documents.purge_expired()


def _search(req: QueryRequest, who: Access, qvec=None):
    """(hits, timings, adaptive decision or None)."""
    if req.mode == adaptive.MODE:
        r = adaptive_retrieve(
            req.query, req.strategy, req.k, qvec=qvec, collection=req.collection, groups=who.groups
        )
        return r.hits, r.timings, r.decision
    hits, timings = retrieve(
        req.query, req.strategy, req.mode, req.k, qvec=qvec, collection=req.collection, groups=who.groups
    )
    return hits, timings, None


def _route_json(decision) -> dict:
    """An extra field for the adaptive mode only, so the other responses keep their shape."""
    return {"route": asdict(decision)} if decision else {}


def _hit_json(h):
    return {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": round(h.score, 5),
            "ranks": h.ranks, "text": h.text, "title": h.title, "page": h.page, "section": h.section}


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    documents.purge_expired()  # every page load asks for this, so uploads do not outlive their TTL
    with conn() as c:
        rows = c.execute(
            "SELECT collection, count(*) FROM chunk_lengths WHERE collection = ANY(%s) GROUP BY 1",
            (list(documents.PUBLIC_COLLECTIONS),),
        ).fetchall()
    counts = dict(rows)
    return {"ok": True, "chunks": sum(counts.values()), "collections": counts, "cache": cache.BACKEND,
            "uploads": settings.uploads_enabled and not settings.auth_enabled,
            **({"adaptive": True} if settings.adaptive_enabled else {})}


@app.post("/ingest", dependencies=[Depends(require_admin)])
def ingest_docs(req: IngestRequest):
    if req.strategy not in STRATEGIES:
        raise HTTPException(400, f"unknown strategy {req.strategy!r}")
    n = ingest([d.model_dump() for d in req.docs], req.strategy)
    # ingest() clears the semantic cache whenever documents change
    return {"docs": len(req.docs), "chunks": n, "strategy": req.strategy, "cache_cleared": n > 0}


@app.post("/documents", dependencies=[Depends(upload_limit)])
def upload_document(file: UploadFile, groups: str | None = Form(None),
                    workspace: str | None = Depends(workspace_header), who: Access = Depends(reader)):
    """Adds a file to a private workspace, creating the workspace when none is sent. With login on it
    goes to the key's tenant, and `groups` (comma separated) limits who may see it."""
    allowed = _groups(groups.split(",") if groups else None, who)
    data = _read(file)
    try:
        return documents.add_document(workspace or documents.new_workspace(), file.filename or "", data,
                                      allowed_groups=allowed)
    except ParseError as e:
        raise HTTPException(422, str(e)) from None


def _read(file: UploadFile) -> bytes:
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is too large. The limit is {settings.max_upload_mb:g} MB.")
    return data


@app.put("/documents/{doc_id}", dependencies=[Depends(upload_limit)])
def replace_document(doc_id: str, file: UploadFile, if_match: int | None = Header(default=None),
                     workspace: str | None = Depends(workspace_header), who: Access = Depends(reader)):
    """Replaces a document with a new version. Until it is stored, searches use the old one. `If-Match`
    with the version from the document list refuses to overwrite somebody else's change."""
    data = _read(file)
    try:
        out = workspace and documents.replace_document(
            workspace, doc_id, file.filename or "", data, who.groups, if_match)
    except ParseError as e:
        raise HTTPException(422, str(e)) from None
    except VersionConflict:
        raise HTTPException(409, "the document has changed since you loaded it") from None
    if not out:
        raise HTTPException(404, "no such document in this workspace")
    return out


@app.put("/documents/{doc_id}/access")
def set_document_access(doc_id: str, req: AccessRequest, workspace: str | None = Depends(workspace_header),
                        who: Access = Depends(reader)):
    """Changes which groups may see a document. Takes effect on the next request."""
    if not settings.auth_enabled:
        raise HTTPException(400, "groups need AUTH_ENABLED")
    allowed = _groups(req.groups, who)
    if not documents.set_access(workspace, doc_id, who.groups, allowed):
        raise HTTPException(404, "no such document in this workspace")
    return {"id": doc_id, "allowed_groups": allowed}


@app.post("/documents/page", dependencies=[Depends(upload_limit)])
async def add_page(req: PageRequest, workspace: str | None = Depends(workspace_header)):
    """Adds a public web page to a private workspace."""
    try:
        name, data = await fetch_page(req.url, int(settings.max_upload_mb * 1024 * 1024))
        return await run_in_threadpool(
            documents.add_document, workspace or documents.new_workspace(), name, data, req.url
        )
    except ParseError as e:
        raise HTTPException(422, str(e)) from None


@app.get("/documents")
def list_documents(workspace: str | None = Depends(workspace_header), who: Access = Depends(reader)):
    return {"documents": documents.list_documents(workspace, who.groups) if workspace else []}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, workspace: str | None = Depends(workspace_header),
                    who: Access = Depends(reader)):
    if not workspace or not documents.delete_document(workspace, doc_id, who.groups):
        raise HTTPException(404, "no such document in this workspace")
    return {"deleted": doc_id}


@app.post("/search", dependencies=[Depends(rate_limit)])
def search(req: QueryRequest, who: Access = Depends(reader)):
    _check(req, who)
    hits, timings, decision = _search(req, who)
    return {"hits": [_hit_json(h) for h in hits], "timings_ms": {k: round(v, 1) for k, v in timings.items()},
            **_route_json(decision)}


@app.post("/explain", dependencies=[Depends(rate_limit)])
def explain_passage(req: ExplainRequest, who: Access = Depends(reader)):
    """The BM25 arithmetic behind one passage of a search result, word by word."""
    _check(req, who)
    out = explain(req.query, req.chunk_id, req.strategy, req.collection, who.groups)
    if out is None:
        raise HTTPException(404, "no such passage in this collection")
    return out


@app.post("/ask", dependencies=[Depends(rate_limit)])
async def ask(req: QueryRequest, who: Access = Depends(reader)):
    """Server-sent events: `meta` first (sources, timings, cache info), then
    `token` events as the model writes, then `done`. `done.refused` is true when the documents
    do not hold the answer: `no_evidence` means the model was never asked, `model` that it declined.
    The adaptive mode adds `evidence_unchecked`: the passages could not be scored, so it refuses too."""
    await run_in_threadpool(_check, req, who)
    tenant = (who.tenant or DEFAULT_TENANT) if settings.auth_enabled else req.tenant

    async def gen():
        t0 = time.perf_counter()
        qvec = await run_in_threadpool(embed_query, req.query)

        # web answers go stale, so they neither read nor fill the cache
        use_cache = req.use_cache and not req.web
        cache_mode = adaptive.cache_mode() if req.mode == adaptive.MODE else req.mode
        version = ""
        if use_cache:
            # read before searching, see documents.answer_version
            version = await run_in_threadpool(documents.answer_version, req.collection, who.groups)
            hit = await run_in_threadpool(
                cache.lookup, qvec, req.strategy, cache_mode, tenant, req.collection, version
            )
            if hit:
                yield _sse("meta", {"cache": "hit", "similarity": hit["cache_similarity"],
                                    "sources": hit["sources"]})
                yield _sse("token", hit["answer"])
                yield _sse("done", {"total_ms": round((time.perf_counter() - t0) * 1000, 1)})
                return

        retrieval_job = run_in_threadpool(_search, req, who, qvec)
        web_hits, web_error = [], None
        if req.web:
            async def fetch_web():
                try:
                    return await web_search(req.query), None
                except httpx.HTTPError as e:
                    log.warning("web search failed: %s", type(e).__name__)
                    return [], "Web search was unavailable, so this answer uses the knowledge base only."

            found, (web_hits, web_error) = await asyncio.gather(retrieval_job, fetch_web())
            hits, timings, decision = found
        else:
            hits, timings, decision = await retrieval_job
        def enough() -> bool:
            return decision.evidence == "passed" if decision else has_evidence(hits, req.mode)

        reworded = False
        if not web_hits and not enough() and (other := await reword(req.query)):
            again = req.model_copy(update={"query": other})
            hits, timings, decision = await run_in_threadpool(_search, again, who)
            reworded = True
        sources = [_hit_json(h) for h in hits]
        for w in web_hits:
            sources.append({"chunk_id": None, "doc_id": w["title"], "score": 0.0, "ranks": {},
                            "text": w["text"], "web": True, "url": w["url"], "title": w["title"]})
        yield _sse("meta", {"cache": "miss", "sources": sources, "web_error": web_error,
                            "timings_ms": {k: round(v, 1) for k, v in timings.items()},
                            **_route_json(decision), **({"reworded": True} if reworded else {})})

        if not web_hits and not enough():
            unchecked = decision is not None and decision.evidence == "unchecked"
            yield _sse("token", NOT_FOUND)
            yield _sse("done", {"total_ms": round((time.perf_counter() - t0) * 1000, 1),
                                "refused": True,
                                "reason": "evidence_unchecked" if unchecked else "no_evidence"})
            return

        parts = []
        first = None
        try:
            async for delta in stream_completion(build_messages(req.query, hits, web_hits)):
                if first is None:
                    first = (time.perf_counter() - t0) * 1000
                parts.append(delta)
                if not settings.verify_claims:
                    yield _sse("token", delta)
        except LLMError as e:
            log.warning("%s", " ".join(str(e).split()))
            yield _sse("error", public_error(e.status))
            return
        except httpx.TimeoutException:
            yield _sse("error", {"message": "The language model did not answer in time. Try again."})
            return
        except httpx.HTTPError as e:
            # sources were already sent; tell the client instead of dropping the stream
            log.warning("LLM request failed: %s", type(e).__name__)
            yield _sse("error", public_error(None))
            return

        answer = "".join(parts)
        if not answer:
            log.warning("model returned no text for model=%s", settings.llm_model)
            yield _sse("error", {"message": "The language model returned an empty answer."})
            return
        refused = is_refusal(answer)
        checked = {}
        if settings.verify_claims:
            failed = []
            if not refused:
                claims = check(answer, [h.context for h in hits] + [w["text"] for w in web_hits])
                failed = [{"sentence": i, "problem": c.problem} for i, c in enumerate(claims) if c.problem]
                answer = annotate(answer, claims)
                checked = {"claims": {"checked": len(claims), "unsupported": failed}}
            yield _sse("token", answer)
            use_cache = use_cache and not failed  # do not repeat an answer that failed a check
        if use_cache and not refused and settings.llm_api_key:
            await run_in_threadpool(
                cache.store, req.query, qvec, req.strategy, cache_mode,
                {"answer": answer, "sources": sources}, tenant, req.collection, version,
            )
        yield _sse("done", {"total_ms": round((time.perf_counter() - t0) * 1000, 1),
                            "first_token_ms": round(first, 1) if first else None,
                            "refused": refused, "reason": "model" if refused else None, **checked})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.delete("/cache", dependencies=[Depends(require_admin)])
def clear_cache():
    return {"cleared": cache.clear()}
