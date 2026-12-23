"""What /search and /ask promise, with search, the cache and the model replaced by stand-ins.

The first half pins the behaviour that existed before adaptive retrieval and must not move.
"""
import json
from dataclasses import replace

import pytest

for name in ("fastapi", "numpy", "psycopg", "psycopg_pool", "pgvector", "multipart"):
    pytest.importorskip(name)

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.config import settings  # noqa: E402
from app.fusion import Hit  # noqa: E402
from app.llm import NOT_FOUND  # noqa: E402

HIT = Hit(1, "d1", "Hotels cost Rs. 6,500.", 2.0, {"dense": 1}, title="Travel", page=2)


class Fake:
    """Records what the endpoint asked for."""

    def __init__(self):
        self.hits = [HIT]
        self.retrieved, self.lookups, self.stored, self.prompts = [], [], [], []
        self.cached = None
        self.reply = ["Rs. 6,500 ", "[1]."]


@pytest.fixture
def fake(monkeypatch):
    f = Fake()

    def retrieve(query, strategy, mode="hybrid_rerank", k=5, **kw):
        f.retrieved.append((query, strategy, mode, k, kw.get("collection")))
        return [replace(h) for h in f.hits], {"dense": 1.0, "total": 2.0}

    async def stream(messages):
        f.prompts.append(messages)
        for part in f.reply:
            yield part

    monkeypatch.setattr(main, "retrieve", retrieve)
    monkeypatch.setattr(main, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(main, "stream_completion", stream)
    monkeypatch.setattr(main.cache, "lookup", lambda *a: f.lookups.append(a) or f.cached)
    monkeypatch.setattr(main.cache, "store", lambda *a: f.stored.append(a))
    monkeypatch.setattr(main.documents, "purge_expired", lambda: 0)
    monkeypatch.setattr(main.documents, "answer_version", lambda *a: "7-abc")
    monkeypatch.setattr(settings, "rate_limit_per_minute", 0)
    monkeypatch.setattr(settings, "llm_api_key", "test")
    return f


@pytest.fixture
def client(fake):
    return TestClient(main.app)  # without `with`, so no database pool or models are opened


def ask(client, **body):
    res = client.post("/ask", json={"query": "hotel limit?", "collection": "handbook", **body})
    assert res.status_code == 200, res.text
    events = []
    for block in res.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


# ---- behaviour that existed before

def test_search_response_shape(client, fake):
    body = client.post("/search", json={"query": "q", "collection": "handbook"}).json()
    assert set(body) == {"hits", "timings_ms"}
    assert set(body["hits"][0]) == {
        "chunk_id", "doc_id", "score", "ranks", "text", "title", "page", "section"}
    assert fake.retrieved == [("q", settings.default_strategy, "hybrid_rerank", 5, "handbook")]


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_explicit_modes_are_passed_through(client, fake, mode):
    events = ask(client, mode=mode)
    assert fake.retrieved[0][2] == mode
    assert fake.lookups[0][2] == mode and fake.stored[0][3] == mode
    assert set(events[0][1]) == {"cache", "sources", "web_error", "timings_ms"}


def test_ask_streams_meta_tokens_done(client, fake):
    events = ask(client)
    assert [name for name, _ in events] == ["meta", "token", "token", "done"]
    assert set(events[-1][1]) == {"total_ms", "first_token_ms", "refused", "reason"}
    assert events[-1][1]["refused"] is False


def test_low_reranker_score_refuses_without_the_model(client, fake):
    fake.hits = [replace(HIT, score=settings.min_rerank_score - 1)]
    events = ask(client)
    assert events[1:] and events[1] == ("token", NOT_FOUND)
    assert events[-1][1]["reason"] == "no_evidence"
    assert not fake.prompts and not fake.stored


def test_model_refusal_is_not_cached(client, fake):
    fake.reply = [NOT_FOUND]
    assert ask(client)[-1][1]["reason"] == "model"
    assert not fake.stored


def test_cache_hit_skips_search(client, fake):
    fake.cached = {"cache_similarity": 0.99, "sources": [], "answer": "cached"}
    assert [name for name, _ in ask(client)] == ["meta", "token", "done"]
    assert not fake.retrieved


@pytest.mark.parametrize("bad", [{"mode": "nope"}, {"collection": "nope"}, {"strategy": "nope"}])
def test_bad_requests_stop_before_cache_and_search(client, fake, bad):
    body = {"query": "q", "collection": "handbook", **bad}
    assert client.post("/search", json=body).status_code == 400
    # /ask checks before it streams
    assert client.post("/ask", json=body).status_code == 400
    assert not fake.lookups and not fake.retrieved


# ---- adaptive mode: off by default

def result(evidence="passed", route="hybrid", reason="agreement", fallback=None, hits=(HIT,)):
    from app.adaptive import Decision, Result
    return Result([replace(h) for h in hits], {"dense": 1.0, "rerank": 2.0, "total": 3.0},
                  Decision(route, reason, evidence, fallback, 3))


@pytest.fixture
def adaptive(monkeypatch, fake):
    """Switches the mode on and lets a test choose what the search returns."""
    fake.adaptive, fake.result = [], result()
    monkeypatch.setattr(settings, "adaptive_enabled", True)
    monkeypatch.setattr(main, "adaptive_retrieve",
                        lambda *a, **kw: fake.adaptive.append((a, kw.get("collection"))) or fake.result)
    return fake


def test_adaptive_is_rejected_while_off(client, fake):
    for path in ("/search", "/ask"):
        assert client.post(path, json={"query": "q", "mode": "adaptive"}).status_code == 400
    assert not fake.lookups and not fake.retrieved


def test_switching_it_on_changes_nothing_else(client, adaptive):
    assert set(client.post("/search", json={"query": "q"}).json()) == {"hits", "timings_ms"}
    assert set(ask(client)[0][1]) == {"cache", "sources", "web_error", "timings_ms"}
    assert not adaptive.adaptive


def test_adaptive_reports_its_route_without_text(client, adaptive):
    route = client.post("/search", json={"query": "secret words", "mode": "adaptive"}).json()["route"]
    assert route == {"route": "hybrid", "reason": "agreement", "evidence": "passed", "fallback": None,
                     "reranked": 3}
    events = ask(client, mode="adaptive")
    assert events[0][1]["route"] == route
    assert [name for name, _ in events] == ["meta", "token", "token", "done"]


@pytest.mark.parametrize("evidence, reason", [("failed", "no_evidence"), ("unchecked", "evidence_unchecked")])
def test_adaptive_refuses_without_evidence(client, adaptive, evidence, reason):
    adaptive.result = result(evidence)
    events = ask(client, mode="adaptive")
    assert events[1] == ("token", NOT_FOUND)
    assert events[-1][1]["refused"] is True and events[-1][1]["reason"] == reason
    assert not adaptive.prompts and not adaptive.stored


def test_adaptive_cache_is_separate_and_follows_the_settings(client, adaptive, monkeypatch):
    ask(client, mode="adaptive")
    first = adaptive.lookups[-1][2]
    assert adaptive.stored[-1][3] == first
    assert first.startswith("adaptive-")
    monkeypatch.setattr(settings, "min_rerank_score", settings.min_rerank_score + 1)
    ask(client, mode="adaptive")
    assert adaptive.lookups[-1][2] not in (first, "hybrid_rerank")


def test_adaptive_checks_the_collection_first(client, adaptive):
    body = {"query": "q", "collection": "nope", "mode": "adaptive"}
    assert client.post("/ask", json=body).status_code == 400
    assert not adaptive.lookups and not adaptive.adaptive


def test_health_mentions_adaptive_only_when_on(client, fake, monkeypatch):
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, *a): return self
        def fetchall(self): return [("scifact", 3)]

    monkeypatch.setattr(main, "conn", Conn)
    assert set(client.get("/health").json()) == {"ok", "chunks", "collections", "cache", "uploads"}
    monkeypatch.setattr(settings, "adaptive_enabled", True)
    assert client.get("/health").json()["adaptive"] is True


# ---- claim checks and rewording: off by default

def test_verification_marks_a_wrong_number_and_does_not_cache_it(client, fake, monkeypatch):
    fake.reply = ["Hotels cost ", "Rs. 6,500 [1]. ", "Hotels in Pune cost Rs. 9,000 [1]."]
    monkeypatch.setattr(settings, "verify_claims", True)
    events = ask(client)
    assert [name for name, _ in events] == ["meta", "token", "done"]  # one piece, after checking
    assert events[1][1].endswith("Rs. 9,000 [1]. (not confirmed by the cited passage)")
    assert events[-1][1]["claims"] == {"checked": 2, "unsupported": [{"sentence": 1, "problem": "number"}]}
    assert not fake.stored

    fake.reply = ["Hotels cost Rs. 6,500 [1]."]
    assert ask(client)[-1][1]["claims"]["unsupported"] == [] and fake.stored
    fake.reply = [NOT_FOUND]
    assert "claims" not in ask(client)[-1][1]


def test_rewording_gives_one_second_chance(client, fake, monkeypatch):
    bad, good = replace(HIT, score=settings.min_rerank_score - 1), HIT

    def retrieve(query, *a, **kw):
        fake.retrieved.append(query)
        return [replace(good if query == "formal words" else bad)], {"total": 1.0}

    monkeypatch.setattr(main, "retrieve", retrieve)
    answers = iter(["formal words"])

    async def reword(question):
        return next(answers, None)

    monkeypatch.setattr(main, "reword", reword)
    events = ask(client)
    assert fake.retrieved == ["hotel limit?", "formal words"]
    assert events[0][1]["reworded"] is True and events[-1][1]["refused"] is False
    assert "Question: hotel limit?" in fake.prompts[0][1]["content"]
    # nothing better: refuse as before
    events = ask(client)
    assert events[-1][1]["reason"] == "no_evidence" and "reworded" not in events[0][1]


@pytest.mark.parametrize("reply, expected", [
    ('"alcohol reimbursement policy"', "alcohol reimbursement policy"), ("is booze covered", None),
    ("", None), ("x" * 400, None)])
def test_reworded_questions_are_checked(monkeypatch, reply, expected):
    import asyncio

    from app import rewrite

    async def stream(messages):
        yield reply

    monkeypatch.setattr(rewrite, "stream_completion", stream)
    monkeypatch.setattr(settings, "llm_api_key", "x")
    assert asyncio.run(rewrite.reword("Is booze covered")) is None  # off by default
    monkeypatch.setattr(settings, "query_rewrite_enabled", True)
    assert asyncio.run(rewrite.reword("Is booze covered")) == expected

    async def broken(messages):
        raise rewrite.LLMError("quota")
        yield

    monkeypatch.setattr(rewrite, "stream_completion", broken)
    assert asyncio.run(rewrite.reword("Is booze covered")) is None


@pytest.mark.parametrize("status, code, words", [
    (429, "quota", "The free AI limit is used up for now"), (404, "llm_failed", "not available right now")])
def test_a_provider_error_is_not_shown_to_visitors(client, fake, monkeypatch, caplog, status, code, words):
    async def broken(messages):
        raise main.LLMError(f'LLM request failed ({status}): [{{"error": "plan of project 123"}}]', status)
        yield

    monkeypatch.setattr(main, "stream_completion", broken)
    body = client.post("/ask", json={"query": "hotel limit"}).text
    assert "event: meta" in body and "Hotels cost" in body  # the passages still arrive
    error = json.loads(body.split("event: error\ndata: ")[1].split("\n")[0])
    assert error["code"] == code and words in error["message"]
    assert "project 123" not in body and "project 123" in caplog.text  # kept for the owner
    assert fake.stored == []
