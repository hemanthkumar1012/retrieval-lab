"""Preparing training pairs: split, leakage checks and hard negatives. Standard library only, so the
tests run without torch.

The rules:
  - a training query that is (almost) the same text as a test query is dropped
  - a training pair is dropped when its answer document also answers a test query
  - queries that share an answer document stay on the same side of the train/validation split
  - hard negatives come from BM25 over the corpus with training queries only
"""
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

NEAR_DUPLICATE = 0.8  # share of words in common (Jaccard)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


@dataclass
class Clean:
    pairs: list[tuple[str, str]]  # (query id, document id)
    report: dict = field(default_factory=dict)


def remove_leaks(train: dict[str, set[str]], test: dict[str, set[str]], text: dict[str, str]) -> Clean:
    """train and test map a query id to its answer documents, text maps a query id to its words."""
    test_words = [set(words(text[q])) for q in test]
    test_docs = set().union(*test.values()) if test else set()
    same_id = [q for q in train if q in test]
    same_text = [q for q in train if q not in test
                 and any(overlap(set(words(text[q])), t) >= NEAR_DUPLICATE for t in test_words)]
    dropped = {*same_id, *same_text}
    before = [(q, d) for q in sorted(train) for d in sorted(train[q])]
    left = [(q, d) for q, d in before if q not in dropped]
    pairs = [(q, d) for q, d in left if d not in test_docs]
    return Clean(pairs, {
        "train_queries": len(train), "test_queries": len(test), "pairs_before": len(before),
        "queries_with_a_test_id": len(same_id), "queries_like_a_test_query": len(same_text),
        "pairs_with_a_test_answer": len(left) - len(pairs), "pairs_kept": len(pairs)})


def split(pairs: list[tuple[str, str]], share: float, seed: int):
    """(train pairs, validation pairs) with no query and no answer document on both sides."""
    parent: dict = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for q, d in pairs:
        parent[root(("q", q))] = root(("d", d))
    groups = defaultdict(list)
    for q, d in pairs:
        groups[root(("q", q))].append((q, d))
    order = sorted(groups.values())
    random.Random(seed).shuffle(order)
    train, val = [], []
    for g in order:
        (val if len(val) < share * len(pairs) else train).extend(g)
    return train, val


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.2, b: float = 0.75):
        self.postings = defaultdict(list)
        lengths = {}
        for d, text in docs.items():
            terms = Counter(words(text))
            lengths[d] = sum(terms.values())
            for t, n in terms.items():
                self.postings[t].append((d, n))
        mean = sum(lengths.values()) / max(len(lengths), 1)
        self.norm = {d: k1 * (1 - b + b * n / mean) for d, n in lengths.items()}
        self.k1, self.n = k1, len(docs)

    def top(self, query: str, k: int) -> list[str]:
        scores: dict[str, float] = defaultdict(float)
        for t in set(words(query)):
            found = self.postings.get(t, [])
            idf = math.log(1 + (self.n - len(found) + 0.5) / (len(found) + 0.5))
            for d, n in found:
                scores[d] += idf * n * (self.k1 + 1) / (n + self.norm[d])
        return sorted(scores, key=lambda d: (-scores[d], d))[:k]


def hard_negatives(pairs, text, bm25: BM25, answers: dict[str, set[str]], each: int, seed: int,
                   depth: int = 30) -> list[tuple[str, str, list[str]]]:
    """For every pair, documents that share words with the query and are not marked as its answer. Some
    of them may be answers nobody marked, which is a known weakness of this method."""
    rng = random.Random(seed)
    out = []
    for q, d in pairs:
        pool = [x for x in bm25.top(text[q], depth) if x not in answers[q]]
        out.append((q, d, rng.sample(pool, min(each, len(pool)))))
    return out
