import pytest

tiktoken = pytest.importorskip("tiktoken")

from app import chunking  # noqa: E402
from app.chunking import chunk, chunk_with_parents, n_tokens  # noqa: E402

TEXT = ("Vitamin D supplementation was studied in a large cohort. Fracture rates were "
        "compared across arms! Did the effect persist after adjustment? ") * 80


def needs_model(name):
    if name.startswith("semantic"):  # embeds the sentences
        pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("name", sorted(chunking.STRATEGIES))
def test_chunks_respect_size_limit(name):
    needs_model(name)
    limit = {"parent_child": 128 + 16}.get(name) or int(name.split("_")[-1])
    chunks = chunking.chunk(TEXT, name)
    assert chunks
    # a little slack: overlap carry-over is decoded from token ids and re-joined
    assert max(chunking.n_tokens(c) for c in chunks) <= limit + 8


@pytest.mark.parametrize("name", sorted(chunking.STRATEGIES))
def test_no_empty_chunks(name):
    needs_model(name)
    assert all(c.strip() for c in chunking.chunk(TEXT, name))


def test_short_text_is_one_chunk():
    assert chunking.chunk("just a few words", "recursive_256") == ["just a few words"]


def test_unknown_strategy():
    with pytest.raises(ValueError):
        chunking.chunk("x", "nope")


def test_sentence_window_never_cuts_mid_sentence():
    for c in chunking.chunk(TEXT, "sentence_256"):
        assert c.rstrip()[-1] in ".!?"


def test_fixed_chunks_cover_the_text():
    chunks = chunking.fixed(TEXT, 128, 0)
    assert "".join(chunks).replace(" ", "") == TEXT.replace(" ", "")


def test_parent_child_chunks_come_from_their_parent():
    text = " ".join(f"Sentence number {i} talks about topic {i // 40}." for i in range(200))
    pairs = chunk_with_parents(text, "parent_child")
    assert len(pairs) > len({p for _, p in pairs}) > 1
    assert all(n_tokens(c) <= 160 and n_tokens(p) <= 540 for c, p in pairs)
    assert chunk(text, "parent_child") == [c for c, _ in pairs]
    assert all(p is None for _, p in chunk_with_parents(text, "recursive_256"))


def test_semantic_chunks_break_where_the_topic_changes(monkeypatch):
    np = pytest.importorskip("numpy")
    from app import embeddings

    monkeypatch.setattr(embeddings, "embed_docs",
                        lambda ts: np.array([[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in ts]))
    cats = " ".join(f"The cat number {i} sleeps on the warm sofa all day long." for i in range(8))
    cars = " ".join(f"The car number {i} drives on the long road all night." for i in range(8))
    assert chunk(f"{cats} {cars}", "semantic_256") == [cats, cars]
