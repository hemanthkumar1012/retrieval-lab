"""How does a running server behave with 10, 50 and 100 people at once?

    ADAPTIVE_ENABLED=true RATE_LIMIT_PER_MINUTE=0 DB_POOL_MAX=16 uvicorn app.main:app
    python -m bench.load_bench http://localhost:8000

Every simulated person sends the next question as soon as the last one is answered, which is much busier
than real people are. /search never uses the answer cache. For /ask, cold means
the cache is switched off, and warm means every question was answered once before. /ask needs a language model behind
the server: use a local stand-in to measure this app and not the model.
"""
import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import httpx
from tabulate import tabulate

from app.load_samples import SAMPLES

from .metrics import percentile

RESULTS = Path(__file__).parent / "results"


async def crowd(client, users: int, jobs: list[dict], path: str) -> dict:
    queue, times, errors, unchecked = list(reversed(jobs)), [], [], []

    async def person():
        while queue:
            body = queue.pop()
            start = time.perf_counter()
            try:
                r = await client.post(path, json=body)
                ok = r.status_code == 200 and "event: error" not in r.text
                if not ok:
                    errors.append(r.status_code)
                elif '"evidence":"unchecked"' in r.text.replace(" ", ""):
                    unchecked.append(1)  # adaptive ran out of time, /ask would refuse
            except httpx.HTTPError as e:
                errors.append(type(e).__name__)
                continue
            times.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(person() for _ in range(users)))
    took = time.perf_counter() - start
    if errors:
        print("  errors:", Counter(errors))
    return {"users": users, "requests": len(jobs), "errors": len(errors), "p50_ms": percentile(times, 50),
            "p95_ms": percentile(times, 95), "unchecked": len(unchecked), "per_second": len(times) / took}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--users", nargs="+", type=int, default=[10, 50, 100])
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--modes", nargs="+", default=["bm25", "hybrid", "adaptive", "hybrid_rerank"])
    ap.add_argument("--ask", action="store_true", help="also measure /ask, cold and warm")
    args = ap.parse_args()

    names = ("questions", "adaptive_cases", "casual_cases")
    questions = [json.loads(line)["question"] for n in names
                 for line in (SAMPLES / f"{n}.jsonl").read_text().splitlines()]
    rows = []
    # uvicorn closes idle connections after 5 s, so never reuse one that old
    limits = httpx.Limits(max_connections=max(args.users), keepalive_expiry=2)
    async with httpx.AsyncClient(base_url=args.url, timeout=120, limits=limits) as client:
        for mode in args.modes:
            for users in args.users:
                n = args.requests if "rerank" not in mode and mode != "adaptive" else args.requests // 3
                jobs = [{"query": questions[i % len(questions)], "mode": mode, "collection": "handbook"}
                        for i in range(n)]
                rows.append({"what": f"/search {mode}", **await crowd(client, users, jobs, "/search")})
                print(rows[-1], flush=True)
        if args.ask:
            for users in args.users:
                for state in ("cold", "warm"):
                    jobs = [{"query": q, "mode": "hybrid", "collection": "handbook", "use_cache": state == "warm"}
                            for q in questions]
                    if state == "warm":
                        await crowd(client, 10, jobs, "/ask")
                    rows.append({"what": f"/ask hybrid, {state} cache", **await crowd(client, users, jobs, "/ask")})
                    print(rows[-1], flush=True)
    text = tabulate([[r["what"], r["users"], r["requests"], r["errors"], r["unchecked"], f"{r['p50_ms']:.0f}", f"{r['p95_ms']:.0f}",
                      f"{r['per_second']:.0f}"] for r in rows], tablefmt="github",
                    headers=["request", "users", "requests", "errors", "out of time", "p50 ms", "p95 ms", "answers per second"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "load.json").write_text(json.dumps(rows, indent=2))
    (RESULTS / "load.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
