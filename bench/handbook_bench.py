"""Does search find the right page, and does the app know when to say no?

    python -m bench.handbook_bench

Runs samples/questions.jsonl over the sample handbook. 32 questions have an answer at a known page
or heading, 16 have none (12 sound like the handbook, 4 are about something else). No LLM is
needed: this measures retrieval and the first refusal gate, the reranker score.

It is a small hand-written set, good for catching mistakes and choosing a sensible threshold. One
question is worth 3 points, so do not read much into small differences.
"""
import json
from pathlib import Path

from tabulate import tabulate

from app.config import settings
from app.db import close_pool, open_pool
from app.load_samples import COLLECTION, SAMPLES, load
from app.retrieval import MODES, retrieve

RESULTS = Path(__file__).parent / "results"


def questions() -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in (SAMPLES / "questions.jsonl").read_text().splitlines()]
    return [r for r in rows if r["answer"]], [r for r in rows if not r["answer"]]


def to_ask(only: str = "all") -> list[tuple[str, bool]]:
    """(question, does it have an answer) for the written-answer check, or just one of the two kinds."""
    good, bad = questions()
    asked = [(q["question"], True) for q in good] + [(q["question"], False) for q in bad]
    return [a for a in asked if only == "all" or a[1] == (only == "answerable")]


def found_at(hits, q: dict) -> int | None:
    """Rank of the first passage from the right document and place."""
    for rank, h in enumerate(hits, start=1):
        if h.doc_id == q["doc"] and q["place"] in (h.page, h.section):
            return rank
    return None


def run() -> dict:
    answerable, unanswerable = questions()
    modes = []
    for ranker in ("bm25", "ts_rank"):
        settings.lexical_ranker = ranker
        for mode in MODES if ranker == "bm25" else ("bm25",):
            ranks = [found_at(retrieve(q["question"], settings.default_strategy, mode, 5,
                                       collection=COLLECTION)[0], q) for q in answerable]
            modes.append({
                "mode": mode if ranker == "bm25" else "ts_rank (old keyword search)",
                "hit@1": sum(r == 1 for r in ranks) / len(ranks),
                "hit@3": sum(r is not None and r <= 3 for r in ranks) / len(ranks),
                "hit@5": sum(r is not None for r in ranks) / len(ranks),
                "missed": [q["question"] for q, r in zip(answerable, ranks, strict=True) if r is None],
            })
    settings.lexical_ranker = "bm25"

    def top(q):
        return retrieve(q["question"], settings.default_strategy, "hybrid_rerank", 5,
                        collection=COLLECTION)[0][0].score

    yes = sorted((top(q), q["question"]) for q in answerable)
    no = sorted(((top(q), q["question"]) for q in unanswerable), reverse=True)
    sweep = [{"threshold": t,
              "answerable_refused": sum(s < t for s, _ in yes) / len(yes),
              "unanswerable_refused": sum(s < t for s, _ in no) / len(no)}
             for t in (-11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0)]
    return {"modes": modes, "gate": sweep, "scores": {"answerable": yes, "unanswerable": no}}


def main():
    open_pool()
    try:
        load()
        out = run()
    finally:
        close_pool()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "handbook.json").write_text(json.dumps(out, indent=2))
    rows = [[m["mode"], *(f"{m[k]:.0%}" for k in ("hit@1", "hit@3", "hit@5"))] for m in out["modes"]]
    text = tabulate(rows, headers=["retrieval", "right place first", "in top 3", "in top 5"],
                    tablefmt="github")
    rows = [[g["threshold"], f"{g['answerable_refused']:.0%}", f"{g['unanswerable_refused']:.0%}"]
            for g in out["gate"]]
    text += "\n\n" + tabulate(rows, tablefmt="github", headers=[
        "minimum reranker score", "good questions refused", "unanswerable refused"])
    (RESULTS / "handbook.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
