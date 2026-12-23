import pytest

pytest.importorskip("tiktoken")

from app.verify import MARK, annotate, check, split_claims  # noqa: E402

P = ["The hotel limit is Rs. 6,500 a night in Mumbai. Taxes are not counted.",
     "KS-5003: the sync queue is stuck. Restart the queue. You get two days."]


def problems(answer):
    return [c.problem for c in check(answer, P)]


def test_supported_sentences():
    answer = "The hotel limit in Mumbai is Rs. 6,500 a night [1]. Taxes are not counted [1]."
    assert problems(answer) == [None, None]
    assert problems("Restart the sync queue for KS-5003 [2].") == [None]
    assert problems("You get 2 days [2].") == [None]  # written as a word in the passage


@pytest.mark.parametrize("answer, problem", [
    ("The hotel limit is Rs. 7,500 a night [1].", "number"),
    ("The hotel limit is Rs. 6,500 a night [2].", "number"),
    ("KS-5004 means the sync queue is stuck [2].", "number"),
    ("The hotel limit in Mumbai is Rs. 6,500.", "uncited"),
    ("The hotel limit is Rs. 6,500 a night [7].", "bad_citation"),
    ("Employees receive free gym memberships and yoga classes [1].", "few_words"),
])
def test_problems(answer, problem):
    assert problems(answer) == [problem]


def test_a_citation_covers_the_sentence_before_it():
    assert problems("The sync queue is stuck. Restart the queue [2].") == [None, None]
    assert problems("The limit is Rs. 9,999. Restart the queue [2].") == ["number", None]
    assert problems("Restart the queue [2]. The limit is high.") == [None, "uncited"]


def test_it_cannot_see_a_reversed_meaning():
    # documented limit: this is wrong, and it passes
    assert problems("Taxes are counted [1].") == [None]


def test_splitting():
    assert split_claims("Pay Rs. 500 now [1]. Then stop. [2]\n\n- One more [1]") == [
        "Pay Rs. 500 now [1].", "Then stop. [2]", "One more [1]"]


def test_the_note_goes_behind_the_failed_sentence():
    text = ("The hotel limit is Rs. 6,500 a night [1]. The limit in Pune is Rs. 9,999 [1].\n\n"
            "Taxes are not counted [1].")
    noted = annotate(text, check(text, P))
    assert noted == text.replace("9,999 [1].", "9,999 [1]." + MARK)
    assert annotate(P[0], []) == P[0]
