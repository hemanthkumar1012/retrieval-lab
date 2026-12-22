"""Adaptive retrieval against always-hybrid and always-rerank, on questions it was not tuned on.

    python -m bench.adaptive_bench                                  # sample handbook, offline
    python -m bench.adaptive_bench --squad dev-v2.0.json --limit 1000
    python -m bench.adaptive_bench --scifact                        # downloads from Hugging Face

No language model is called. Times are retrieval only (embedding the question included), so they
leave out the seconds a model takes to write.

Every method answers a question before the next question starts, in an order that rotates, so all
of them share the same machine conditions. Passages are collapsed to documents before scoring, from
the same 20 passages per method. `rerank 40` is the depth bench/run_bench.py uses, `rerank 20` is
what the API does.

    passed, no answer   unanswerable questions the refusal gate let through to the model. The model
                        may still refuse, so this is an upper bound on unsupported answers, not a
                        count of them.

The data goes into its own collections. The script refuses a database that is not on this machine
unless --allow-remote is given.
"""
import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from tabulate import tabulate

from app.adaptive import adaptive_retrieve
from app.config import settings
from app.db import close_pool, conn, open_pool
from app.ingest import ingest_sections
from app.llm import has_evidence
from app.load_samples import COLLECTION, SAMPLES, load
from app.parsing import Parsed, Section
from app.retrieval import retrieve

from .metrics import dedupe_docs, mrr_at_k, ndcg_at_k, percentile, recall_at_k

RESULTS = Path(__file__).parent / "results"
DEPTH = 20


def fixed(mode: str, depth: int = 20):
    def run(q, collection):
        hits, t = retrieve(q, settings.default_strategy, mode, DEPTH, rerank_depth=depth,
                           collection=collection)
        # an upper bound: a tiny collection can have fewer passages than the depth
        read = depth if mode == "hybrid_rerank" else 0
        return hits, t["total"], has_evidence(hits, mode), mode, read
    return run


def adaptive(q, collection):
    r = adaptive_retrieve(q, settings.default_strategy, DEPTH, collection=collection)
    d = r.decision
    return r.hits, r.timings["total"], d.evidence == "passed", f"{d.route}/{d.reason}", d.reranked


METHODS = {"bm25": fixed("bm25"), "dense": fixed("dense"), "hybrid": fixed("hybrid"),
           "rerank 20": fixed("hybrid_rerank"), "rerank 40": fixed("hybrid_rerank", 40), "adaptive": adaptive}


# ---- data: (name, collection, [{q, relevant: {key: grade}, kind}], key function)

def handbook():
    load()
    cases = [json.loads(line) for line in (SAMPLES / "adaptive_cases.jsonl").read_text().splitlines()]
    rows = [{"q": c["question"], "kind": c["kind"],
             "relevant": {f"{c['doc']}#{c['place']}": 1} if "doc" in c else {}} for c in cases]
    return "handbook cases", COLLECTION, rows, lambda h: f"{h.doc_id}#{h.page or h.section}"


def squad(path: str, limit: int | None, seed: int):
    """SQuAD 2.0 (CC BY-SA 4.0). The document to find is the paragraph the question was written for."""
    articles = json.loads(Path(path).read_text())["data"]
    collection = f"bench_{Path(path).stem.replace('.', '_')}"
    docs, rows = {}, []
    for a in articles:
        for i, p in enumerate(a["paragraphs"]):
            doc_id = f"{collection}:{a['title']}:{i}"
            docs[doc_id] = (a["title"].replace("_", " "), p["context"])
            rows += [{"q": q["question"], "relevant": {} if q["is_impossible"] else {doc_id: 1},
                      "kind": "no_answer" if q["is_impossible"] else "answerable"} for q in p["qas"]]
    with conn() as c:
        have = {r[0] for r in c.execute("SELECT id FROM documents WHERE collection = %s", (collection,))}
    for doc_id, (title, text) in docs.items():
        if doc_id not in have:
            ingest_sections(doc_id, Parsed(title, [Section(text)]), settings.default_strategy, collection)
    random.Random(seed).shuffle(rows)
    return f"SQuAD 2.0 {Path(path).stem}", collection, rows[:limit], lambda h: h.doc_id


def scifact(limit: int | None):
    from app.ingest import ingest

    from .run_bench import load_scifact, scifact_docs_present
    docs, queries, rel, n = load_scifact(limit)
    docs = list(docs)
    if scifact_docs_present(settings.default_strategy, [d["id"] for d in docs])[0] < n:
        ingest(iter(docs), settings.default_strategy)
    rows = [{"q": q, "relevant": rel[i], "kind": "answerable"} for i, q in queries]
    return "SciFact test", "scifact", rows, lambda h: h.doc_id


# ---- scoring

def evaluate(rows, collection, key) -> dict:
    names = list(METHODS)
    out = {m: [] for m in names}
    for m in names:  # model load and cold database pages stay out of the numbers
        METHODS[m]("warm up question", collection)
    for i, row in enumerate(rows):
        for m in names[i % len(names):] + names[:i % len(names)]:
            hits, ms, evidence, route, read = METHODS[m](row["q"], collection)
            ranked = dedupe_docs([key(h) for h in hits])
            rel = row["relevant"]
            out[m].append({
                "kind": row["kind"], "answerable": bool(rel), "ms": ms, "evidence": evidence,
                "route": route, "read": read, "hit1": mrr_at_k(ranked, rel, 1),
                "recall5": recall_at_k(ranked, rel, 5), "mrr10": mrr_at_k(ranked, rel, 10),
                "ndcg10": ndcg_at_k(ranked, rel, 10),
            })
    return out


def paired_interval(a, b, seed: int, rounds: int = 2000) -> tuple[float, float, float]:
    """Mean of a - b per question, with a 95% bootstrap interval."""
    diff = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diff, k=len(diff))) for _ in range(rounds))
    return statistics.fmean(diff), means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def summarise(runs: dict, seed: int) -> dict:
    methods = {}
    for m, rows in runs.items():
        good = [r for r in rows if r["answerable"]]
        bad = [r for r in rows if not r["answerable"]]
        methods[m] = {
            **{k: statistics.fmean(r[k] for r in good) for k in ("hit1", "recall5", "mrr10", "ndcg10")},
            "p50_ms": percentile([r["ms"] for r in rows], 50),
            "p95_ms": percentile([r["ms"] for r in rows], 95),
            "mean_ms": statistics.fmean(r["ms"] for r in rows),
            "passages_read": statistics.fmean(r["read"] for r in rows),
            "false_refusals": sum(not r["evidence"] for r in good), "answerable": len(good),
            "unanswerable_passed": sum(r["evidence"] for r in bad), "unanswerable": len(bad),
        }
    good = [i for i, r in enumerate(runs["adaptive"]) if r["answerable"]]
    against = {
        other: {k: paired_interval([runs["adaptive"][i][k] for i in good],
                                   [runs[other][i][k] for i in good], seed) for k in ("hit1", "ndcg10")}
        for other in ("hybrid", "rerank 20")
    }
    routes, shown = {}, ("adaptive", "hybrid", "rerank 20")
    for route, n in Counter(r["route"] for r in runs["adaptive"]).most_common():
        at = [i for i in good if runs["adaptive"][i]["route"] == route]
        routes[route] = {"n": n, "answerable": len(at), **{
            m: statistics.fmean(runs[m][i]["hit1"] for i in at) if at else None for m in shown}}
    gate = sum(a["evidence"] != b["evidence"]
               for a, b in zip(runs["adaptive"], runs["rerank 20"], strict=True))
    return {"methods": methods, "adaptive_minus": against, "routes": routes, "gate_disagreements": gate}


def as_markdown(name: str, s: dict) -> str:
    first = next(iter(s["methods"].values()))
    table = tabulate(
        [[m, *(f"{v[k]:.3f}" for k in ("hit1", "recall5", "mrr10", "ndcg10")),
          *(f"{v[k]:.0f}" for k in ("p50_ms", "p95_ms", "mean_ms")), f"{v['passages_read']:.1f}",
          v["false_refusals"], v["unanswerable_passed"]] for m, v in s["methods"].items()],
        headers=["method", "top 1", "R@5", "MRR@10", "nDCG@10", "p50 ms", "p95 ms", "mean ms",
                 "passages read", f"wrongly refused (of {first['answerable']})",
                 f"passed, no answer (of {first['unanswerable']})"],
        tablefmt="github", disable_numparse=True)
    lines = [f"### {name}", "", table, ""]
    for other, d in s["adaptive_minus"].items():
        lines.append(f"- adaptive minus {other}: " + ", ".join(
            f"{label} {d[k][0]:+.3f} (95% interval {d[k][1]:+.3f} to {d[k][2]:+.3f})"
            for k, label in (("hit1", "top 1"), ("ndcg10", "nDCG@10"))))
    lines.append(f"- refusal gate decisions that differ from rerank 20: {s['gate_disagreements']}")
    rows = [[r, v["n"], *("" if v[m] is None else f"{v[m]:.3f}" for m in ("adaptive", "hybrid", "rerank 20"))]
            for r, v in s["routes"].items()]
    return "\n".join(lines) + "\n\n" + tabulate(
        rows, headers=["route/reason", "questions", "adaptive top 1", "hybrid top 1", "rerank 20 top 1"],
        tablefmt="github", disable_numparse=True) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--squad", metavar="FILE", help="path to a SQuAD 2.0 json file")
    ap.add_argument("--scifact", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--allow-remote", action="store_true")
    args = ap.parse_args()
    local = urlsplit(settings.database_url).hostname in ("localhost", "127.0.0.1", "db")
    if not local and not args.allow_remote:
        ap.error("DATABASE_URL is not a local database")

    open_pool()
    try:
        name, collection, rows, key = (squad(args.squad, args.limit, args.seed) if args.squad
                                       else scifact(args.limit) if args.scifact else handbook())
        runs = evaluate(rows, collection, key)
    finally:
        close_pool()
    summary = summarise(runs, args.seed)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"adaptive_{collection}"
    config = {k: v for k, v in settings.model_dump().items() if k.startswith(("adaptive_", "min_rerank"))}
    out.with_suffix(".json").write_text(json.dumps(
        {"name": name, "seed": args.seed, "questions": len(rows), "config": config, **summary}, indent=2))
    text = as_markdown(f"{name}, {len(rows)} questions", summary)
    out.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
