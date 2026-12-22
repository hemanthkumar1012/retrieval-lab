"""BEIR datasets through the app's own index and search: SciFact, NFCorpus and FiQA.

    python -m bench.beir_bench nfcorpus
    python -m bench.beir_bench fiqa --queries 300 --hnsw

    dataset    documents   test queries   licence of the data
    scifact    5,183       300            CC BY-NC 2.0
    nfcorpus   3,633       323            free for research, see the NutritionFacts dataset page
    fiqa       57,638      648            free for research (WWW'18 challenge)

They are downloaded from Hugging Face and never stored in this repo. Only the test split is scored, and
nothing is tuned on it. With EMBED_MODEL set, the same command measures another embedding model.

--hnsw compares the approximate vector index with an exact scan for several ef_search values.
"""
import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from tabulate import tabulate

from app.adaptive import adaptive_retrieve
from app.config import settings
from app.db import close_pool, conn, open_pool
from app.embeddings import embed_query
from app.index import index_name
from app.ingest import ingest_sections
from app.parsing import Parsed, Section
from app.retrieval import MODES, dense_search_vec, retrieve

from .metrics import dedupe_docs, mrr_at_k, ndcg_at_k, percentile, recall_at_k

RESULTS = Path(__file__).parent / "results"
DATASETS = ("scifact", "nfcorpus", "fiqa")
DEPTH = 20


def load(name: str, split: str = "test"):
    """(documents, [(query id, text)], {query id: {doc id: grade}})"""
    from datasets import load_dataset

    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels = load_dataset(f"BeIR/{name}-qrels", split=split)
    rel: dict[str, dict[str, int]] = defaultdict(dict)
    for r in qrels:
        if r["score"] > 0:
            rel[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])
    text = {str(q["_id"]): q["text"] for q in queries}
    docs = [{"id": str(d["_id"]), "title": d["title"] or "", "text": d["text"] or ""} for d in corpus]
    return docs, [(q, text[q]) for q in rel if q in text], rel


def index(name: str, docs, strategy: str) -> str:
    collection = f"bench_{name}"
    with conn() as c:
        have = {r[0] for r in c.execute(
            "SELECT DISTINCT doc_id FROM chunks WHERE collection = %s AND strategy = %s",
            (collection, index_name(strategy)))}
    start = time.time()
    for i, d in enumerate(docs):
        doc_id = f"{collection}:{d['id']}"
        text = f"{d['title']}. {d['text']}" if d["title"] else d["text"]
        if doc_id not in have and text.strip():
            ingest_sections(doc_id, Parsed(d["title"], [Section(text)]), strategy, collection)
        if i % 5000 == 4999:
            print(f"  {i + 1} documents, {time.time() - start:.0f}s", flush=True)
    with conn() as c:
        c.execute("ANALYZE chunks")
    return collection


def search(mode, text, strategy, collection):
    if mode == "adaptive":
        r = adaptive_retrieve(text, strategy, DEPTH, collection=collection)
        return r.hits, r.timings["total"]
    hits, t = retrieve(text, strategy, mode, DEPTH, collection=collection)
    return hits, t["total"]


def hnsw(queries, strategy: str, collection: str) -> str:
    """Recall@10 against the exact answer, and time, per ef_search."""
    vectors = [embed_query(text) for _, text in queries]
    settings.exact_scan_below = 10**9
    exact, took = [], []
    for v in vectors:
        s = time.perf_counter()
        exact.append({h.chunk_id for h in dense_search_vec(v, index_name(strategy), 10, collection)})
        took.append((time.perf_counter() - s) * 1000)
    rows = [["exact scan", "1.000", f"{percentile(took, 50):.1f}", f"{percentile(took, 95):.1f}"]]
    settings.exact_scan_below = 0
    for ef in (10, 20, 40, 100, 200, 400):
        settings.hnsw_ef_search = ef
        found, took = [], []
        for v, want in zip(vectors, exact, strict=True):
            s = time.perf_counter()
            got = {h.chunk_id for h in dense_search_vec(v, index_name(strategy), 10, collection)}
            took.append((time.perf_counter() - s) * 1000)
            found.append(len(got & want) / max(len(want), 1))
        rows.append([f"HNSW, ef_search {ef}", f"{statistics.fmean(found):.3f}",
                     f"{percentile(took, 50):.1f}", f"{percentile(took, 95):.1f}"])
    return tabulate(rows, headers=["vector index", "recall@10 of the exact result", "p50 ms", "p95 ms"],
                    tablefmt="github", disable_numparse=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("--strategy", default=settings.default_strategy)
    ap.add_argument("--modes", nargs="*", default=[*MODES, "adaptive"])
    ap.add_argument("--queries", type=int, default=None, help="a random sample instead of all")
    ap.add_argument("--hnsw", action="store_true")
    args = ap.parse_args()

    docs, queries, rel = load(args.dataset)
    if args.queries and args.queries < len(queries):
        queries = random.Random(17).sample(queries, args.queries)
    open_pool()
    try:
        collection = index(args.dataset, docs, args.strategy)
        with conn() as c:
            chunks = c.execute("SELECT count(*) FROM chunks WHERE collection = %s AND strategy = %s",
                               (collection, index_name(args.strategy))).fetchone()[0]
        runs = {}
        for mode in args.modes:
            search(mode, "warm up", args.strategy, collection)
            runs[mode] = []
            for qid, text in queries:
                hits, ms = search(mode, text, args.strategy, collection)
                ranked = dedupe_docs([h.doc_id.split(":", 1)[1] for h in hits])
                runs[mode].append({"q": qid, "ms": ms, "ndcg10": ndcg_at_k(ranked, rel[qid], 10),
                                   "recall10": recall_at_k(ranked, rel[qid], 10),
                                   "mrr10": mrr_at_k(ranked, rel[qid], 10)})
            print(f"  {mode} done", flush=True)
        sweep = hnsw(queries, args.strategy, collection) if args.hnsw else ""
    finally:
        close_pool()

    table = tabulate(
        [[m, *(f"{statistics.fmean(r[k] for r in rows):.3f}" for k in ("ndcg10", "recall10", "mrr10")),
          *(f"{percentile([r['ms'] for r in rows], p):.0f}" for p in (50, 95))] for m, rows in runs.items()],
        headers=["retrieval", "nDCG@10", "recall@10", "MRR@10", "p50 ms", "p95 ms"],
        tablefmt="github", disable_numparse=True)
    text = (f"### {args.dataset}: {len(docs)} documents, {chunks} chunks, {len(queries)} queries, "
            f"embedder {settings.embed_model}\n\n{table}\n" + (f"\n{sweep}\n" if sweep else ""))
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"beir_{args.dataset}_{settings.embed_model}"
    out.with_name(out.name + ".json").write_text(json.dumps({"dataset": args.dataset, "model": settings.embed_model,
                                                             "chunks": chunks, "runs": runs}))
    out.with_name(out.name + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
