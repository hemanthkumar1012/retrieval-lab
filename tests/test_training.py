"""The data rules of the training pipeline and the comparison of two models. No torch needed."""
import pytest

from bench.compare_models import compare, interval
from train.data import BM25, hard_negatives, remove_leaks, split

TEXT = {"1": "Aspirin lowers the risk of stroke in adults", "2": "Vitamin D prevents colds",
        "3": "aspirin lowers the risk of stroke in adults!", "4": "Zinc speeds up healing",
        "5": "Exercise improves sleep"}


def test_leaks_are_removed_and_counted():
    train = {"1": {"a"}, "2": {"b", "c"}, "4": {"t"}, "5": {"e"}}
    test = {"3": {"t"}, "5": {"z"}}
    clean = remove_leaks(train, test, TEXT)
    # 1 is worded like test query 3, the answer of 4 also answers 3, and 5 is a test query itself
    assert clean.pairs == [("2", "b"), ("2", "c")]
    assert clean.report["queries_like_a_test_query"] == 1
    assert clean.report["queries_with_a_test_id"] == 1
    assert clean.report["pairs_with_a_test_answer"] == 1


def test_split_shares_nothing_and_repeats():
    pairs = [(f"q{i}", f"d{i // 3}") for i in range(90)] + [("q0", "d9")]
    train, val = split(pairs, 0.1, seed=1)
    assert sorted(train + val) == sorted(pairs) and 9 <= len(val) <= 15
    for side in (0, 1):
        assert not {p[side] for p in train} & {p[side] for p in val}
    assert split(pairs, 0.1, seed=1) == (train, val)
    assert split(pairs, 0.1, seed=2) != (train, val)


def test_hard_negatives_share_words_and_are_never_an_answer():
    docs = {"a": "aspirin and stroke risk", "b": "aspirin and stroke in mice", "c": "aspirin dose",
            "d": "bread recipe"}
    bm25 = BM25(docs)
    assert bm25.top("aspirin stroke risk", 1) == ["a"]
    rows = hard_negatives([("1", "a")], TEXT, bm25, {"1": {"a", "b"}}, each=2, seed=1)
    assert rows == [("1", "a", ["c"])]


def test_comparison_is_paired():
    def run(values):
        return {"runs": {"dense": [{"q": str(i), "ndcg10": v} for i, v in enumerate(values)]}}

    base = [0.2, 0.9, 0.4, 0.6] * 25
    assert compare(run(base), run([v + 0.1 for v in base]), "ndcg10")[0][-1] == "better"
    assert compare(run(base), run([v - 0.1 for v in base]), "ndcg10")[0][-1] == "worse"
    assert compare(run(base), run(base[::-1]), "ndcg10")[0][-1] == "no clear difference"
    with pytest.raises(ValueError):
        compare(run(base), run(base[:-1]), "ndcg10")
    assert interval([1.0, 1.0]) == (1.0, 1.0, 1.0)
