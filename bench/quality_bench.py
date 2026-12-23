"""The 500 cases in samples/eval: is the right place found, and does the app refuse at the right time?

    python -m bench.quality_bench                 # search and the first refusal check, no model
    python -m bench.quality_bench --answers 60    # also writes answers with LLM_*, costs model calls

Refusal precision: of the questions refused, how many really had no answer. Recall: of the questions with
no answer, how many were refused. Without --answers these describe only the check before the model, whose
job is to be precise. The model's own refusals come after it.
"""
import argparse
import asyncio
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from tabulate import tabulate

from app.adaptive import adaptive_retrieve
from app.config import settings
from app.db import close_pool, conn, open_pool
from app.ingest import ingest_sections
from app.llm import NOT_FOUND, LLMError, build_messages, has_evidence, is_refusal, stream_completion
from app.load_samples import SAMPLES, load
from app.parsing import Parsed, Section
from app.retrieval import retrieve
from app.verify import check

RESULTS = Path(__file__).parent / "results"
EVAL = SAMPLES / "eval"
K = 5


def load_corpora():
    load()
    docs = [json.loads(line) for line in (EVAL / "squad_corpus.jsonl").read_text().splitlines()]
    with conn() as c:
        have = {r[0] for r in c.execute("SELECT id FROM documents WHERE collection = 'eval_squad'")}
    for d in docs:
        if d["id"] not in have:
            ingest_sections(d["id"], Parsed(d["title"], [Section(d["text"])]),
                            settings.default_strategy, "eval_squad")


def look_up(case: dict, mode: str):
    """(hits, is there evidence)"""
    if mode == "adaptive":
        r = adaptive_retrieve(case["question"], settings.default_strategy, K, collection=case["collection"])
        return r.hits, r.decision.evidence == "passed"
    hits, _ = retrieve(case["question"], settings.default_strategy, mode, K, collection=case["collection"])
    return hits, has_evidence(hits, mode)


def places_found(hits, case: dict) -> tuple[bool, bool, bool]:
    """(right place first, all needed places in the results, right document in the results)"""
    wanted = {(case["doc"], p) for p in case["places"]} or {(case["doc"], None)}
    got = [(h.doc_id, (h.page or h.section) if case["places"] else None) for h in hits]
    return bool(got) and got[0] in wanted, wanted <= set(got), case["doc"] in {h.doc_id for h in hits}


async def write(case, hits) -> str:
    return "".join([part async for part in stream_completion(build_messages(case["question"], hits))])


def ratio(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="hybrid_rerank")
    ap.add_argument("--answers", type=int, default=0, metavar="N", help="write answers for N random cases")
    ap.add_argument("--pause", type=float, default=6.0)
    args = ap.parse_args()
    if args.answers and not settings.llm_api_key:
        sys.exit("LLM_API_KEY is not set")

    cases = [json.loads(line) for line in (EVAL / "cases.jsonl").read_text().splitlines()]
    groups, refused = defaultdict(lambda: [0, 0, 0, 0]), {True: [0, 0], False: [0, 0]}
    open_pool()
    try:
        load_corpora()
        found = {}
        for case in cases:
            hits, evidence = found[case["id"]] = look_up(case, args.mode)
            none = case["doc"] is None
            refused[none][0] += not evidence
            refused[none][1] += 1
            if not none:
                g = groups[case["collection"], case["kind"]]
                for i, ok in enumerate((True, *places_found(hits, case))):
                    g[i] += ok
        answers = []
        for case in random.Random(3).sample(cases, args.answers):
            hits, evidence = found[case["id"]]
            text = asyncio.run(_answer(case, hits, args.pause)) if evidence else NOT_FOUND
            claims = [] if is_refusal(text) else check(text, [h.context for h in hits])
            answers.append({"id": case["id"], "answerable": case["doc"] is not None, "answer": text,
                            "refused": is_refusal(text), "claims": len(claims),
                            "unsupported": [c.problem for c in claims if c.problem]})
    except LLMError as e:
        sys.exit(f"stopped: {e}")
    finally:
        close_pool()

    rows = [[f"{c}, {k}", ratio(first, n), ratio(every, n), ratio(doc, n)]
            for (c, k), (n, first, every, doc) in sorted(groups.items())]
    total = [sum(g[i] for g in groups.values()) for i in range(4)]
    rows.append(["all", *(ratio(total[i], total[0]) for i in (1, 2, 3))])
    wrong, right = refused[False][0], refused[True][0]
    text = tabulate(rows, tablefmt="github", headers=[
        "questions with an answer", "right place first", f"all places in top {K}", f"document in top {K}"])
    text += (f"\n\nRefused before the model: precision {ratio(right, right + wrong)}, recall "
             f"{ratio(right, refused[True][1])}, answerable questions refused {ratio(wrong, refused[False][1])}.\n")
    if answers:
        no = [a for a in answers if not a["answerable"]]
        yes = [a for a in answers if a["answerable"]]
        said_no = [a for a in answers if a["refused"]]
        claims = sum(a["claims"] for a in answers)
        flagged = sum(len(a["unsupported"]) for a in answers)
        text += (f"\nWith answers by `{settings.llm_model}` for {len(answers)} random cases: refusal precision "
                 f"{ratio(sum(not a['answerable'] for a in said_no), len(said_no))}, recall "
                 f"{ratio(sum(a['refused'] for a in no), len(no))}, answerable refused "
                 f"{ratio(sum(a['refused'] for a in yes), len(yes))}, sentences flagged by the claim checker "
                 f"{ratio(flagged, claims)}.\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"quality_{args.mode}.md").write_text(text)
    (RESULTS / f"quality_{args.mode}.json").write_text(json.dumps(
        {"mode": args.mode, "groups": {"/".join(k): v for k, v in groups.items()}, "refused": refused,
         "answers": answers}, indent=2, default=str))
    print(text)


async def _answer(case, hits, pause: float) -> str:
    text = await write(case, hits)
    await asyncio.sleep(pause)
    return text


if __name__ == "__main__":
    main()
