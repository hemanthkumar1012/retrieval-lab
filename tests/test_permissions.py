"""Versions, tenants and permissions, through the real API and a real Postgres.

Needs TEST_DATABASE_URL, like test_sql_integration.py, and works in its own schema. The embedder and
reranker are stand-ins, so no model files are needed.
"""
import hashlib
import json
import os
import threading
from pathlib import Path

import pytest

URL = os.getenv("TEST_DATABASE_URL")
if not URL:
    pytest.skip("set TEST_DATABASE_URL to run the permission tests", allow_module_level=True)
for name in ("numpy", "psycopg", "psycopg_pool", "pgvector", "fastapi", "httpx", "multipart", "tiktoken"):
    pytest.importorskip(name)

import numpy as np  # noqa: E402
import psycopg  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from psycopg_pool import ConnectionPool  # noqa: E402

from app import adaptive, auth, db, documents, ingest, main, retrieval  # noqa: E402
from app.config import settings  # noqa: E402

SCHEMA = "_t_perm"
ROOT = Path(__file__).resolve().parent.parent


def vector(text: str):
    """Texts that share words point in similar directions."""
    v = np.zeros(384, dtype=np.float32)
    for word in text.lower().replace(".", " ").replace("?", " ").split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1
    return v / (np.linalg.norm(v) or 1)


@pytest.fixture(scope="module", params=["new database", "migrated database"])
def database(request):
    """The same tests on a fresh schema and on one that went through the migrations."""
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        c.execute(f"CREATE SCHEMA {SCHEMA}")
        c.execute(f"SET search_path = {SCHEMA}, public")
        c.execute((ROOT / "sql/init.sql").read_text())
        if request.param == "migrated database":
            # take away what migration 003 adds, then add it back, twice
            c.execute("""DROP TABLE corpus_revisions, api_keys;
                         DROP FUNCTION bump_corpus_revision() CASCADE;
                         ALTER TABLE documents DROP content_hash, DROP version, DROP allowed_groups;
                         ALTER TABLE chunks DROP chunk_key, DROP index_version, DROP parent""")
            for _ in range(2):
                c.execute((ROOT / "sql/migrations/003_versions_and_permissions.sql").read_text())
    old = db.pool
    db.pool = ConnectionPool(URL, min_size=1, max_size=8, configure=db._configure, open=True,
                             kwargs={"options": f"-c search_path={SCHEMA},public", "prepare_threshold": None})
    with db.conn() as c:
        assert c.execute("SELECT current_schema()").fetchone()[0] == SCHEMA
    yield
    db.pool.close()
    db.pool = old
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


@pytest.fixture
def app(database, monkeypatch):
    with db.conn() as c:
        c.execute("DELETE FROM documents")
        c.execute("DELETE FROM api_keys")
        c.execute("DELETE FROM semantic_cache")
    embedded = []

    def embed_docs(texts):
        embedded.extend(texts)
        return np.array([vector(t) for t in texts])

    monkeypatch.setattr(ingest, "embed_docs", embed_docs)
    monkeypatch.setattr(ingest, "chunk_with_parents",
                        lambda text, strategy: [(p, None) for p in text.split("\n\n") if p])
    for module in (main, retrieval, adaptive):
        monkeypatch.setattr(module, "embed_query", vector)
    for module in (retrieval, adaptive):
        monkeypatch.setattr(module, "rerank_scores",
                            lambda q, ps, batch_size=16: [10 * float(vector(q) @ vector(p)) for p in ps])

    async def stream(messages):
        app.prompts.append(messages[1]["content"])
        if app.while_writing:
            app.while_writing()
        yield "Answer [1]."

    monkeypatch.setattr(main, "stream_completion", stream)
    for name, value in {"rate_limit_per_minute": 0, "uploads_per_minute": 0, "llm_api_key": "x",
                        "auth_enabled": False, "exact_scan_below": 2000, "adaptive_enabled": True}.items():
        monkeypatch.setattr(settings, name, value)
    app = type("App", (), {})()
    app.http, app.embedded, app.prompts, app.while_writing = TestClient(main.app), embedded, [], None
    return app


def upload(app, text, headers=None, groups=None, name="a.txt"):
    r = app.http.post("/documents", files={"file": (name, text.encode())}, headers=headers,
                      data={"groups": groups} if groups else None)
    assert r.status_code == 200, r.text
    return r.json()


def search(app, query, collection, headers=None, mode="hybrid"):
    body = {"query": query, "collection": collection, "mode": mode}
    r = app.http.post("/search", json=body, headers=headers)
    return [h["text"] for h in r.json()["hits"]] if r.status_code == 200 else r.status_code


def ask(app, query, collection, headers=None, **body):
    r = app.http.post("/ask", json={"query": query, "collection": collection, **body}, headers=headers)
    if r.status_code != 200:
        return r.status_code
    meta = json.loads(r.text.split("data: ", 1)[1].split("\n")[0])
    return meta["cache"], [s["text"] for s in meta["sources"]]


# ---- versions

def test_a_replacement_keeps_unchanged_chunks_and_their_embeddings(app):
    doc = upload(app, "alpha one\n\nbeta two\n\ngamma three")
    ws = {"x-workspace": doc["workspace"]}

    def chunks():
        with db.conn() as c:
            return dict(c.execute("SELECT text, id FROM chunks WHERE doc_id = %s ORDER BY idx", (doc["id"],)))

    before = chunks()
    app.embedded.clear()
    files = {"file": ("a.txt", b"gamma three\n\nalpha one\n\ndelta four")}
    r = app.http.put(f"/documents/{doc['id']}", files=files, headers=ws)
    assert r.status_code == 200 and r.json()["id"] == doc["id"]
    after = chunks()
    assert list(after) == ["gamma three", "alpha one", "delta four"]
    assert after["alpha one"] == before["alpha one"] and after["gamma three"] == before["gamma three"]
    assert app.embedded == ["delta four"]
    assert app.http.get("/documents", headers=ws).json()["documents"][0]["version"] == 2


def test_the_same_job_twice_changes_nothing(app):
    doc = upload(app, "alpha one")
    with db.conn() as c:
        rev = documents.answer_version(doc["workspace"])
        again = c.execute("SELECT version, content_hash FROM documents").fetchone()
    app.embedded.clear()
    assert upload(app, "alpha one", {"x-workspace": doc["workspace"]})["id"] == doc["id"]
    with db.conn() as c:
        assert c.execute("SELECT version, content_hash FROM documents").fetchone() == again
    assert app.embedded == []
    # the lifetime is extended, which counts as a change, so the revision may only move forward
    assert int(documents.answer_version(doc["workspace"]).split("-")[0]) >= int(rev.split("-")[0])


def test_a_failed_replacement_leaves_the_old_version(app, monkeypatch):
    doc = upload(app, "alpha one")
    ws = {"x-workspace": doc["workspace"]}
    bad = app.http.put(f"/documents/{doc['id']}", files={"file": ("a.pdf", b"%PDF-1.4 broken")}, headers=ws)
    assert bad.status_code == 422
    # a crash in the middle of the transaction
    real = ingest.embed_docs
    monkeypatch.setattr(ingest, "embed_docs", lambda texts: [np.zeros(3)] * len(texts))  # wrong size
    with pytest.raises(psycopg.Error):
        app.http.put(f"/documents/{doc['id']}", files={"file": ("a.txt", b"other text")}, headers=ws)
    monkeypatch.setattr(ingest, "embed_docs", real)
    assert search(app, "alpha", doc["workspace"]) == ["alpha one"]


def test_two_replacements_at_once(app):
    doc = upload(app, "start")
    texts = [f"common part\n\nonly {i}" for i in range(6)]
    errors = []

    def put(text):
        try:
            documents.replace_document(doc["workspace"], doc["id"], "a.txt", text.encode())
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=put, args=(t,)) for t in texts]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    with db.conn() as c:
        got = [r[0] for r in c.execute("SELECT text FROM chunks ORDER BY idx")]
        assert c.execute("SELECT version FROM documents").fetchone()[0] == 7
    assert "\n\n".join(got) in texts  # one complete version, never a mixture

    # with If-Match the slower writer is told instead of winning
    r = app.http.put(f"/documents/{doc['id']}", files={"file": ("a.txt", b"late")},
                     headers={"x-workspace": doc["workspace"], "if-match": "3"})
    assert r.status_code == 409


def test_two_people_saving_the_same_version(app, monkeypatch):
    """Both looked at version 1 and pass every check up to the transaction. Only one may win."""
    doc = upload(app, "start")
    ready, real, results = threading.Barrier(4), ingest.embed_docs, []

    def embed_together(texts):
        ready.wait(5)
        return real(texts)

    monkeypatch.setattr(ingest, "embed_docs", embed_together)

    def save(i):
        try:
            documents.replace_document(doc["workspace"], doc["id"], "a.txt", f"text {i}".encode(),
                                       expected_version=1)
            results.append("saved")
        except ingest.VersionConflict:
            results.append("conflict")

    threads = [threading.Thread(target=save, args=(i,)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["conflict"] * 3 + ["saved"]


def test_an_answer_written_during_a_change_is_never_served(app):
    doc = upload(app, "the limit is 100")
    ws = doc["workspace"]
    app.while_writing = lambda: documents.replace_document(ws, doc["id"], "a.txt", b"the limit is 200")
    assert ask(app, "what is the limit", ws)[0] == "miss"  # built from 100, stored after the change
    app.while_writing = None
    assert ask(app, "what is the limit", ws) == ("miss", ["the limit is 200"])
    assert ask(app, "what is the limit", ws) == ("hit", ["the limit is 200"])

    app.while_writing = lambda: documents.delete_document(ws, doc["id"])
    ask(app, "what is that limit now", ws)
    app.while_writing = None
    assert ask(app, "what is that limit now", ws) == ("miss", [])


def test_cached_answers_follow_the_settings(app, monkeypatch):
    doc = upload(app, "the limit is 100")
    ask(app, "what is the limit", doc["workspace"])
    monkeypatch.setattr(settings, "llm_model", "another-model")
    assert ask(app, "what is the limit", doc["workspace"])[0] == "miss"


def test_a_second_embedding_model_has_its_own_index(app, monkeypatch):
    from app import embeddings, index

    doc = upload(app, "alpha one\n\nbeta two")
    ws = doc["workspace"]
    # the new "model" turns every vector around, so mixing the two would find the wrong chunk
    monkeypatch.setattr(embeddings, "embed_docs", lambda ts: np.array([np.roll(vector(t), 7) for t in ts]))
    old = settings.embed_model
    assert index.build("new-model", settings.default_strategy) == 2
    assert index.build("new-model", settings.default_strategy) == 0  # finished, nothing to do
    assert settings.embed_model == old  # building does not switch

    monkeypatch.setattr(settings, "embed_model", "new-model")
    monkeypatch.setattr(retrieval, "embed_query", lambda q: np.roll(vector(q), 7))
    assert search(app, "beta", ws, mode="dense") == ["beta two", "alpha one"]
    with pytest.raises(ValueError):
        index.drop("new-model")  # in use

    # switching back needs nothing but the setting
    monkeypatch.setattr(settings, "embed_model", old)
    monkeypatch.setattr(retrieval, "embed_query", vector)
    assert search(app, "beta", ws, mode="dense") == ["beta two", "alpha one"]

    # a replaced document leaves no old text behind in the other index
    documents.replace_document(ws, doc["id"], "a.txt", b"gamma three")
    monkeypatch.setattr(settings, "embed_model", "new-model")
    assert search(app, "beta", ws) == []
    monkeypatch.setattr(settings, "embed_model", old)
    index.build("new-model", settings.default_strategy)
    assert index.drop("new-model") == 1


# ---- tenants and permissions

@pytest.fixture
def people(app, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)

    def key(tenant, *groups):
        return {"authorization": f"Bearer {auth.create_key(tenant, 'test', groups)}"}

    return {"hr": key("acme", "hr"), "dev": key("acme", "dev"), "both": key("acme", "hr", "dev"),
            "other": key("globex", "hr", "dev")}


MODES = ["dense", "bm25", "hybrid", "hybrid_rerank", "adaptive"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("small", [True, False])  # exact scan and the shared HNSW index
def test_search_shows_only_what_the_reader_may_see(app, people, monkeypatch, mode, small):
    monkeypatch.setattr(settings, "exact_scan_below", 2000 if small else 0)
    upload(app, "salary bands for acme", people["hr"], groups="hr")
    upload(app, "salary day for acme", people["dev"])
    upload(app, "salary rules of globex", people["other"])
    everyone, secret = "salary day for acme", "salary bands for acme"
    assert set(search(app, "salary", "tn_acme", people["hr"], mode)) == {everyone, secret}
    assert search(app, "salary", "tn_acme", people["dev"], mode) == [everyone]
    assert search(app, "salary", "tn_globex", people["other"], mode) == ["salary rules of globex"]
    assert search(app, "salary", "tn_acme", people["other"], mode) == 403
    assert search(app, "salary", "tn_acme", None, mode) == 403


def test_hidden_documents_do_not_change_scores(app, people):
    upload(app, "salary day is friday", people["dev"])
    upload(app, "lunch is at noon", people["dev"])

    def score():
        r = app.http.post("/search", json={"query": "salary", "collection": "tn_acme", "mode": "bm25"},
                          headers=people["dev"])
        return r.json()["hits"][0]["score"]

    before = score()
    for i in range(5):
        upload(app, f"salary secret {i}", people["hr"], groups="hr")
    assert score() == before


def test_the_explanation_keeps_hidden_documents_hidden(app, people):
    upload(app, "salary bands", people["hr"], groups="hr")
    upload(app, "salary day is friday", people["dev"])

    def why(chunk_id, person):
        body = {"query": "salary", "collection": "tn_acme", "chunk_id": chunk_id}
        return app.http.post("/explain", json=body, headers=person)

    r = app.http.post("/search", json={"query": "salary", "collection": "tn_acme"}, headers=people["hr"])
    ids = {h["text"]: h["chunk_id"] for h in r.json()["hits"]}
    assert why(ids["salary bands"], people["hr"]).status_code == 200
    assert why(ids["salary bands"], people["dev"]).status_code == 404
    assert why(ids["salary bands"], people["other"]).status_code == 403
    # not even the counts give away that another document has the word
    seen = why(ids["salary day is friday"], people["dev"]).json()
    assert seen["passages"] == 1 and seen["words"][0]["passages_with_word"] == 1


def test_the_body_cannot_choose_the_tenant(app, people):
    body = {"query": "q", "collection": "handbook", "tenant": "globex"}
    assert app.http.post("/search", json=body, headers=people["hr"]).status_code == 403
    for bad in ("Bearer nope", "Basic abc", "Bearer "):
        r = app.http.post("/search", json={"query": "q"}, headers={"authorization": bad})
        assert r.status_code == 401
    assert app.http.post("/documents", files={"file": ("a.txt", b"x")}).status_code == 401
    # a workspace id is no way around it
    assert search(app, "q", "ws_" + "a" * 32, people["hr"]) == 403
    # public collections stay open to everybody
    assert search(app, "q", "handbook") == []


def test_cached_answers_are_not_shared_between_people(app, people):
    upload(app, "salary bands", people["hr"], groups="hr")
    upload(app, "salary day", people["hr"])
    upload(app, "salary day", people["other"])
    q = "tell me the salary"
    assert ask(app, q, "tn_acme", people["hr"])[0] == "miss"
    assert ask(app, q, "tn_acme", people["hr"])[0] == "hit"
    cache, sources = ask(app, q, "tn_acme", people["dev"])
    assert cache == "miss" and sources == ["salary day"]
    assert ask(app, q, "tn_globex", people["other"]) == ("miss", ["salary day"])
    assert all("bands" not in p for p in app.prompts[1:])


def test_revoking_access_works_on_the_next_request(app, people):
    doc = upload(app, "salary bands", people["both"])
    q = "tell me the salary"
    ask(app, q, "tn_acme", people["dev"])
    assert ask(app, q, "tn_acme", people["dev"])[0] == "hit"
    r = app.http.put(f"/documents/{doc['id']}/access", json={"groups": ["hr"]}, headers=people["both"])
    assert r.status_code == 200
    assert ask(app, q, "tn_acme", people["dev"]) == ("miss", [])
    assert ask(app, q, "tn_acme", people["hr"])[1] == ["salary bands"]

    # the document cannot be listed, replaced, shared or deleted either
    assert app.http.get("/documents", headers=people["dev"]).json()["documents"] == []
    url = f"/documents/{doc['id']}"
    for who in ("dev", "other"):
        assert app.http.put(url, files={"file": ("a.txt", b"x")}, headers=people[who]).status_code == 404
        assert app.http.put(url + "/access", json={"groups": None}, headers=people[who]).status_code == 404
        assert app.http.delete(url, headers=people[who]).status_code == 404

    # and a revoked key stops at once
    with db.conn() as c:
        c.execute("UPDATE api_keys SET groups = '{}' WHERE groups = '{hr}'")
    assert ask(app, q, "tn_acme", people["hr"]) == ("miss", [])
    with db.conn() as c:
        prefix = c.execute("SELECT left(key_hash, 12) FROM api_keys WHERE groups = '{}'").fetchone()[0]
    assert auth.revoke_key(prefix) == 1
    assert ask(app, q, "tn_acme", people["hr"]) == 401


def test_sharing_only_with_your_own_groups(app, people):
    files = {"file": ("a.txt", b"x")}
    r = app.http.post("/documents", files=files, data={"groups": "finance"}, headers=people["hr"])
    assert r.status_code == 403


def test_the_same_file_from_two_people(app, people):
    a = upload(app, "salary bands", people["hr"], groups="hr")
    b = upload(app, "salary bands", people["dev"])  # does not learn that it already exists
    assert a["id"] != b["id"]
    assert search(app, "salary", "tn_acme", people["dev"]) == ["salary bands"]


def test_replacing_a_document_keeps_its_permissions(app, people):
    doc = upload(app, "salary bands", people["hr"], groups="hr")
    files = {"file": ("a.txt", b"salary bands 2027")}
    r = app.http.put(f"/documents/{doc['id']}", files=files, headers=people["hr"])
    assert r.status_code == 200
    assert search(app, "salary", "tn_acme", people["dev"]) == []


def test_without_login_nothing_changes(app):
    doc = upload(app, "alpha one")
    assert search(app, "alpha", doc["workspace"]) == ["alpha one"]
    files = {"file": ("a.txt", b"x")}
    assert app.http.post("/documents", files=files, data={"groups": "hr"}).status_code == 400
    listed = app.http.get("/documents", headers={"x-workspace": doc["workspace"]}).json()["documents"][0]
    assert "allowed_groups" not in listed
