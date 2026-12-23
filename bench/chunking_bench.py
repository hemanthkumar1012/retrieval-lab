"""Which chunking works best on long documents?

    python -m bench.chunking_bench

The 12 SQuAD articles in samples/eval are glued back together into whole articles, so every strategy has to
cut them itself. A question counts as found when one of the passages the model would read comes from the
right article and contains the answer. Bigger passages contain more by luck, so the table also shows how
many tokens the model has to read for its five passages.
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from tabulate import tabulate

from app.chunking import STRATEGIES, n_tokens
from app.db import close_pool, conn, open_pool
from app.ingest import ingest_sections
from app.load_samples import SAMPLES
from app.parsing import Parsed, Section
from app.retrieval import retrieve

RESULTS = Path(__file__).parent / "results"
COLLECTION = "bench_articles"


def plain(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--modes", nargs="+", default=["hybrid", "hybrid_rerank"])
    args = ap.parse_args()

    articles = defaultdict(list)
    for line in (SAMPLES / "eval/squad_corpus.jsonl").read_text().splitlines():
        d = json.loads(line)
        articles[d["title"]].append(d["text"])
    cases = [json.loads(line) for line in (SAMPLES / "eval/cases.jsonl").read_text().splitlines()]
    cases = [c for c in cases if c["collection"] == "eval_squad" and c["doc"]]

    rows = []
    open_pool()
    try:
        for s in args.strategies:
            for title, parts in articles.items():
                ingest_sections(f"{COLLECTION}:{title}", Parsed(title, [Section("\n\n".join(parts))]), s, COLLECTION)
            with conn() as c:
                chunks = c.execute("SELECT count(*) FROM chunks WHERE collection = %s AND strategy = %s",
                                   (COLLECTION, s)).fetchone()[0]
            for mode in args.modes:
                at = {1: 0, 3: 0, 5: 0}
                read = []
                for case in cases:
                    title = case["doc"].split(":")[1].replace("_", " ")
                    hits, _ = retrieve(case["question"], s, mode, 5, collection=COLLECTION)
                    good = [h.title == title and f" {plain(case['answer'])} " in f" {plain(h.context)} " for h in hits]
                    for k in at:
                        at[k] += any(good[:k])
                    read.append(sum(n_tokens(t) for t in {h.context for h in hits}))
                rows.append({"strategy": s, "mode": mode, "chunks": chunks, "tokens": statistics.fmean(read),
                             **{f"top{k}": v / len(cases) for k, v in at.items()}})
                print(rows[-1], flush=True)
    finally:
        close_pool()
    text = tabulate([[r["strategy"], r["mode"], r["chunks"], *(f"{r[f'top{k}']:.1%}" for k in (1, 3, 5)),
                      f"{r['tokens']:.0f}"] for r in rows], tablefmt="github",
                    headers=["chunking", "retrieval", "chunks", "answer in 1st", "in top 3", "in top 5",
                             "tokens the model reads"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "chunking.json").write_text(json.dumps(rows, indent=2))
    (RESULTS / "chunking.md").write_text(f"{len(cases)} questions, {len(articles)} articles\n\n{text}\n")
    print(text)


if __name__ == "__main__":
    main()
