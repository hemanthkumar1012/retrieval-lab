"""The adaptive router and its evidence check. No database or model files."""
import pytest

for name in ("numpy", "psycopg", "psycopg_pool", "pgvector"):
    pytest.importorskip(name)

from app import adaptive  # noqa: E402
from app.adaptive import Signals, choose_route, identifiers, order_and_check, read_signals  # noqa: E402
from app.config import settings  # noqa: E402
from app.fusion import Hit  # noqa: E402
from app.llm import has_evidence  # noqa: E402

GOOD, BAD = 3.0, -11.0


def hits(*ids):
    return [Hit(i, f"d{i}", f"text {i}") for i in ids]


@pytest.fixture
def model(monkeypatch):
    """A reranker with fixed scores per passage. Unknown passages score BAD."""
    class Model:
        scores, calls, error, seconds = {}, [], None, 0.0

    m = Model()
    m.calls = []
    clock = [0.0]

    def rerank_scores(query, passages, batch_size=16):
        m.calls.append(len(passages))
        clock[0] += m.seconds * len(passages)
        if m.error:
            raise m.error
        return [m.scores.get(p, BAD) for p in passages]

    monkeypatch.setattr(adaptive, "rerank_scores", rerank_scores)
    monkeypatch.setattr(adaptive.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(adaptive, "_ms_per_passage", None)  # as in a new process
    return m


def test_identifiers():
    assert identifiers("What does error KS-5003 mean?") == ["ks-5003"]
    assert identifiers("fp204 and ISO-27001") == ["fp204", "iso-27001"]
    for ordinary in ("P1 ticket", "IL-6 and CD4", "the 2011 world cup", "Rs. 25,000", "COVID-19"):
        assert identifiers(ordinary) == []


def test_identifier_must_be_in_the_text_exactly():
    lex = [Hit(1, "d", "KS-5003: the queue is stuck")]
    assert read_signals("KS-5003", [], lex, 1, 1).identifier_match
    assert not read_signals("KS-500", [], lex, 1, 1).identifier_match
    assert not read_signals("KS-5003 or KS-4012", [], lex, 2, 1).identifier_match


@pytest.mark.parametrize("signals, expected", [
    (Signals(identifiers=1, identifier_match=True, terms=1), ("keywords", "identifier")),
    (Signals(identifiers=1, terms=5, coverage=1.0, agree=True), ("rerank", "identifier_not_found")),
    (Signals(terms=2, coverage=1.0, agree=True), ("rerank", "short_query")),
    (Signals(terms=5, coverage=1.0, agree=True), ("hybrid", "agreement")),
    (Signals(terms=5, coverage=0.6, agree=True), ("rerank", "low_coverage")),
    (Signals(terms=5, coverage=1.0), ("rerank", "disagreement")),  # a paraphrase usually lands here
    (Signals(), ("rerank", "short_query")),
])
def test_routes(signals, expected):
    assert choose_route(signals) == expected


def test_confident_route_keeps_its_order_after_a_good_probe(model):
    model.scores = {"text 2": GOOD}
    pool = hits(*range(1, 21))
    got, d = order_and_check("q", "hybrid", "agreement", pool, pool, 5)
    assert [h.chunk_id for h in got] == [1, 2, 3, 4, 5]
    assert (d.route, d.evidence, d.fallback, model.calls) == ("hybrid", "passed", None, [3])


def test_low_probe_reads_everything_before_refusing(model):
    pool = hits(*range(1, 21))
    model.scores = {"text 15": GOOD}
    got, d = order_and_check("q", "hybrid", "agreement", pool, pool, 5)
    assert got[0].chunk_id == 15
    assert (d.route, d.evidence, d.fallback, model.calls) == ("rerank", "passed", "low_probe", [3, 20])

    model.scores = {}
    _, d = order_and_check("q", "hybrid", "agreement", pool, pool, 5)
    assert d.evidence == "failed"


def test_probe_just_above_the_threshold_is_not_trusted(model):
    model.scores = {f"text {i}": settings.min_rerank_score + 0.5 for i in (1, 2, 3)}
    pool = hits(*range(1, 21))
    _, d = order_and_check("q", "hybrid", "agreement", pool, pool, 5)
    assert d.fallback == "low_probe" and d.evidence == "passed" and d.reranked == 20


def test_missing_reranker_is_not_evidence(model):
    model.error = FileNotFoundError("model.onnx")
    pool = hits(1, 2, 3, 4)
    for route in ("keywords", "hybrid", "rerank"):
        got, d = order_and_check("q", route, "x", pool, pool, 2)
        assert [h.chunk_id for h in got] == [1, 2]
        assert (d.evidence, d.fallback) == ("unchecked", "reranker_unavailable")


def test_out_of_time(model, monkeypatch):
    monkeypatch.setattr(settings, "adaptive_rerank_budget_ms", 1000)
    pool = hits(*range(1, 21))

    model.seconds = 0.3  # the probe alone takes 900 ms, so nothing else fits
    model.scores = {"text 1": GOOD}
    got, d = order_and_check("q", "rerank", "disagreement", pool, pool, 5)
    assert [h.chunk_id for h in got] == [1, 2, 3, 4, 5]
    assert (d.evidence, d.fallback) == ("passed", "budget")
    model.scores = {}
    assert order_and_check("q", "rerank", "disagreement", pool, pool, 5)[1].evidence == "unchecked"

    model.seconds = 0.05  # some passages fit, the unread rest keep their place behind them
    model.scores = {"text 4": GOOD}
    got, d = order_and_check("q", "rerank", "disagreement", pool, pool, 20)
    assert got[0].chunk_id == 4 and 3 < d.reranked < 20
    assert [h.chunk_id for h in got[d.reranked:]] == list(range(d.reranked + 1, 21))
    model.scores = {}
    assert order_and_check("q", "rerank", "x", pool, pool, 5)[1].evidence == "unchecked"


def test_known_speed_saves_the_probe(model, monkeypatch):
    pool = hits(*range(1, 21))
    model.scores, model.seconds = {"text 9": GOOD}, 0.01
    order_and_check("q", "rerank", "x", pool, pool, 5)
    order_and_check("q", "rerank", "x", pool, pool, 5)
    assert model.calls == [3, 20, 20]

    # one slow moment must not switch reranking off for good: the probe measures again
    monkeypatch.setattr(adaptive, "_ms_per_passage", 5000.0)
    got, d = order_and_check("q", "rerank", "x", pool, pool, 5)
    assert model.calls == [3, 20, 20, 3, 20]
    assert got[0].chunk_id == 9 and (d.evidence, d.fallback) == ("passed", None)


def test_a_close_meaning_is_evidence_without_the_reranker(model, monkeypatch):
    """The refusal rule accepts either score, and the cosine is known before any reranking."""
    pool = hits(*range(1, 21))
    pool[2].similarity = settings.min_dense_score + 0.1
    got, d = order_and_check("q", "hybrid", "agreement", pool, pool, 5)
    assert (d.evidence, d.reranked, model.calls) == ("passed", 0, [])  # the probe is not needed either

    model.error = FileNotFoundError("model.onnx")
    assert order_and_check("q", "rerank", "x", pool, pool, 5)[1].evidence == "passed"
    model.error, model.seconds = None, 1.0  # far too slow
    d = order_and_check("q", "rerank", "x", pool, pool, 5)[1]
    assert (d.evidence, d.fallback) == ("passed", "budget")

    # it has to be one of the passages that are returned
    pool[2].similarity, pool[9].similarity = None, 0.9
    assert order_and_check("q", "rerank", "x", pool, pool, 5)[1].evidence == "unchecked"


def test_nothing_found(model):
    got, d = order_and_check("q", "rerank", "short_query", [], [], 5)
    assert got == [] and d.evidence == "failed" and model.calls == []


def test_the_old_gate_never_approves_an_unknown_mode():
    assert not has_evidence([Hit(1, "d", "t", 99.0)], "adaptive")
    assert has_evidence([Hit(1, "d", "t", -99.0)], "hybrid")


def test_adaptive_is_off_by_default():
    assert type(settings).model_fields["adaptive_enabled"].default is False
