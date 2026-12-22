"""Do the retrieved passages say anything about the question? Shared by /ask and adaptive retrieval."""

from .config import settings
from .fusion import Hit


def is_near(hits: list[Hit]) -> bool:
    """Is one of them close in meaning? Known from the vector search, before any reranking."""
    return max((h.similarity or 0.0 for h in hits), default=0.0) >= settings.min_dense_score


def is_relevant(reranked: list[Hit]) -> bool:
    """Refuses only when both models find nothing: the cross-encoder and the embedder."""
    return reranked[0].score >= settings.min_rerank_score or is_near(reranked)
