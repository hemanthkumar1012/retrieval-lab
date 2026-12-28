from dataclasses import dataclass, field, replace

RRF_K = 60  # damps the lead of the very first places


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    text: str
    score: float = 0.0
    ranks: dict = field(default_factory=dict)  # which retriever ranked it where
    title: str | None = None
    page: int | None = None
    section: str | None = None
    similarity: float | None = None  # cosine, for passages the vector search found
    parent: str | None = None  # the larger passage this one was cut from (parent_child chunking)

    @property
    def context(self) -> str:
        """What the model gets to read."""
        return self.parent or self.text


def rrf(lists: dict[str, list[Hit]], k: int = RRF_K, weights: dict[str, float] | None = None) -> list[Hit]:
    """Reciprocal rank fusion. Scores are on different scales between
    cosine and BM25, so fuse on rank instead of raw score."""
    weights = weights or {}
    merged: dict[int, Hit] = {}
    for name, hits in lists.items():
        w = weights.get(name, 1.0)
        for rank, h in enumerate(hits, start=1):
            m = merged.setdefault(h.chunk_id, replace(h, score=0.0, ranks={}))
            if m.similarity is None:
                m.similarity = h.similarity
            m.score += w / (k + rank)
            m.ranks[name] = rank
    return sorted(merged.values(), key=lambda h: h.score, reverse=True)
