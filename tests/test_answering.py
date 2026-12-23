from app.config import settings
from app.fusion import Hit
from app.llm import NOT_FOUND, build_messages, has_evidence, is_refusal


def hit(score, **kw):
    return Hit(1, "d", "text", score, **kw)


def test_gate_uses_the_reranker_score_only_where_there_is_one():
    low, high = settings.min_rerank_score - 1, settings.min_rerank_score + 1
    assert has_evidence([hit(high)], "hybrid_rerank")
    assert not has_evidence([hit(low)], "hybrid_rerank")
    assert has_evidence([hit(low)], "dense")  # cosine and rank scores mean something else
    assert not has_evidence([], "dense")


def test_refusals_are_recognised():
    assert is_refusal(NOT_FOUND)
    assert is_refusal("  I could not find this in the documents")
    assert not is_refusal("Two days [1]. I could not find this in the documents for contractors.")


def test_the_model_is_told_where_a_passage_comes_from():
    hits = [hit(1, title="Leave Policy", section="Sick leave"), hit(1, title="Travel", page=2), hit(1)]
    user = build_messages("q", hits)[1]["content"]
    assert "[1] (Leave Policy, Sick leave) text" in user
    assert "[2] (Travel, page 2) text" in user
    assert "[3] text" in user


def test_a_close_meaning_keeps_an_informal_question_alive():
    low = settings.min_rerank_score - 1
    assert has_evidence([hit(low), hit(low, similarity=settings.min_dense_score + 0.01)], "hybrid_rerank")
    assert not has_evidence([hit(low, similarity=settings.min_dense_score - 0.01)], "hybrid_rerank")
    assert not has_evidence([hit(low)], "hybrid_rerank")  # found by keywords only
