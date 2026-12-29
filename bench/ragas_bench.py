"""Are the written answers true to the documents, and do they answer the question?

    pip install -r requirements.txt -r requirements-eval.txt
    LLM_API_KEY=... LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai \\
    LLM_MODEL=<current Gemini Flash model> python -m bench.ragas_bench

Every question in samples/questions.jsonl goes through the same steps as /ask: search, the refusal
gate, then the model. Ragas then scores the answers:

    faithfulness      share of the claims in the answer that the retrieved passages support
    answer relevancy  how closely the answer matches the question that was asked

Refusals are counted apart, because Ragas has no useful score for a correct "I could not find this".
The same model writes and judges, so it may go easy on itself. JUDGE_MODEL picks another one.

About 150 model calls. Free Gemini keys allow only a few a minute, so calls run one at a time with a
pause between questions, and finished questions are kept in bench/results/ragas_rows.jsonl. If a
quota stops the run, start it again and it continues from there. --fresh starts over.
--only unanswerable checks just the refusals: at most 16 calls and no judge.
"""
import argparse
import asyncio
import json
import math
import os
import statistics
import sys
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # read when ragas is imported

from openai import APIStatusError, AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

from app.config import settings
from app.db import close_pool, open_pool
from app.embeddings import embed_docs
from app.llm import NOT_FOUND, LLMError, build_messages, has_evidence, is_refusal, stream_completion
from app.load_samples import COLLECTION, load
from app.retrieval import retrieve

from .handbook_bench import to_ask

RESULTS = Path(__file__).parent / "results"
ROWS = RESULTS / "ragas_rows.jsonl"


class LocalEmbeddings(BaseRagasEmbedding):
    """Relevancy compares questions by meaning. The app's own model does that without an API call."""

    def embed_text(self, text: str, **_) -> list[float]:
        return embed_docs([text])[0].tolist()

    async def aembed_text(self, text: str, **_) -> list[float]:
        return self.embed_text(text)


async def answer(question: str) -> tuple[str, list[str], str | None]:
    """(answer, passages, who refused). Mirrors /ask in app/main.py."""
    hits, _ = retrieve(question, settings.default_strategy, "hybrid_rerank", 5, collection=COLLECTION)
    passages = [h.text for h in hits]
    if not has_evidence(hits, "hybrid_rerank"):
        return NOT_FOUND, passages, "gate"
    text = "".join([part async for part in stream_completion(build_messages(question, hits))])
    if not text:
        raise LLMError("the model returned an empty answer")
    return text, passages, "model" if is_refusal(text) else None


def summarise(rows: list[dict]) -> dict:
    good = [r for r in rows if r["answerable"]]
    bad = [r for r in rows if not r["answerable"]]

    def mean(key):
        values = [r[key] for r in good if r.get(key) is not None]
        return statistics.mean(values) if values else None

    return {
        "model": settings.llm_model,
        "judge": os.getenv("JUDGE_MODEL") or settings.llm_model,
        "answerable": len(good),
        "unanswerable": len(bad),
        "scored": sum(r.get("faithfulness") is not None for r in good),
        "faithfulness": mean("faithfulness"),
        "answer_relevancy": mean("answer_relevancy"),
        "wrongly_refused": sum(r["refused_by"] is not None for r in good),
        "correctly_refused": sum(r["refused_by"] is not None for r in bad),
        "correctly_refused_by_gate": sum(r["refused_by"] == "gate" for r in bad),
    }


def as_markdown(s: dict) -> str:
    def score(v):
        return "not scored" if v is None else f"{v:.3f}"

    return "\n".join([
        f"Answers by `{s['model']}`, judged by `{s['judge']}`.", "",
        "| measure | result |", "|---|---|",
        f"| faithfulness ({s['scored']} answers) | {score(s['faithfulness'])} |",
        f"| answer relevancy | {score(s['answer_relevancy'])} |",
        f"| answerable questions wrongly refused | {s['wrongly_refused']} of {s['answerable']} |",
        f"| unanswerable questions refused | {s['correctly_refused']} of {s['unanswerable']} |",
        f"| of those, stopped before calling the model | {s['correctly_refused_by_gate']} |", "",
    ])


async def run(args) -> list[dict]:
    client = AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url, max_retries=6)
    judge = llm_factory(os.getenv("JUDGE_MODEL") or settings.llm_model, client=client, max_tokens=8192)
    faithfulness = Faithfulness(llm=judge)
    relevancy = AnswerRelevancy(llm=judge, embeddings=LocalEmbeddings(), strictness=1)

    todo = to_ask(args.only)
    if args.limit:
        todo = todo[:args.limit]
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()] if ROWS.exists() else []
    seen = {r["question"] for r in rows}

    for i, (question, answerable) in enumerate(todo, start=1):
        if question in seen:
            continue
        text, passages, refused_by = await answer(question)
        row = {"question": question, "answerable": answerable, "answer": text, "refused_by": refused_by}
        if refused_by is None and answerable:  # an answer that should not exist needs no score
            f = (await faithfulness.ascore(
                user_input=question, response=text, retrieved_contexts=passages)).value
            row["faithfulness"] = None if math.isnan(f) else f  # no claims found in the answer
            row["answer_relevancy"] = (await relevancy.ascore(user_input=question, response=text)).value
        rows.append(row)
        with ROWS.open("a") as out:
            out.write(json.dumps(row) + "\n")
        if refused_by:
            note = f"refused by {refused_by}"
        elif answerable:
            note = f"faithfulness {row['faithfulness']}"
        else:
            note = f"NOT REFUSED: {json.dumps(text)}"
        print(f"[{i}/{len(todo)}] {question}  ->  {note}", flush=True)
        if refused_by != "gate":
            await asyncio.sleep(args.pause)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--only", choices=["all", "answerable", "unanswerable"], default="all",
                    help="ask just one kind of question")
    ap.add_argument("--pause", type=float, default=12.0, help="seconds to wait between questions")
    ap.add_argument("--fresh", action="store_true", help="forget finished questions")
    args = ap.parse_args()
    if not settings.llm_api_key:
        sys.exit("LLM_API_KEY is not set")

    RESULTS.mkdir(exist_ok=True)
    if args.fresh:
        ROWS.unlink(missing_ok=True)
    open_pool()
    try:
        load()
        rows = asyncio.run(run(args))
    except (LLMError, APIStatusError) as e:
        sys.exit(f"stopped: {e}\nFinished questions are saved. Run the same command again to continue.")
    finally:
        close_pool()
    summary = summarise(rows)
    (RESULTS / "ragas.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    (RESULTS / "ragas.md").write_text(as_markdown(summary))
    print("\n" + as_markdown(summary))


if __name__ == "__main__":
    main()
