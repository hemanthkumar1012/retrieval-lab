"""Builds samples/eval/cases.jsonl: 500 questions with the place that answers them, or none.

    python scripts/make_eval_set.py path/to/squad/dev-v2.0.json

The handbook questions were written for this repo and have not been reviewed by a second person. The
others come from the SQuAD 2.0 dev split (Rajpurkar et al., CC BY-SA 4.0), which was written and checked
by crowd workers. The `review` field says which is which. The choice of SQuAD questions is random with a
fixed seed and looks at nothing but whether they have an answer.
"""
import json
import random
import re
import sys
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
TOTAL, ARTICLES, SEED = 500, 12, 29

# answers that need two places
MULTI = [
    ("I drove my own car 40 km and had lunch at a client's office. What can I claim?",
     "Rs. 440 for the car (Rs. 11 per kilometre) and Rs. 800 for food that day.",
     "travel-and-expense-policy.pdf", [2]),
    ("What must I attach for a Rs. 900 taxi, and by when must I claim it?",
     "A receipt, because it is above Rs. 500, within 30 days.", "travel-and-expense-policy.pdf", [3]),
    ("I booked a flight 5 days before travel. Who approves it, and can I claim it after 45 days?",
     "The department head approves the late booking. The claim needs a reason and approval from the finance "
     "controller.", "travel-and-expense-policy.pdf", [1, 3]),
    ("Which hotel limit applies in Delhi and how soon must I submit the bill?",
     "Rs. 6,500 a night, within 30 days.", "travel-and-expense-policy.pdf", [2, 3]),
    ("How many days of annual and sick leave do I get in total each year?",
     "33 days: 21 of annual leave and 12 of sick leave.", "leave-policy.docx", ["Annual leave", "Sick leave"]),
    ("Can I combine unused leave from last year with parental leave as a partner?",
     "Up to 5 unused days can be used until 31 March, and partners get 4 weeks.", "leave-policy.docx",
     ["Carrying leave over", "Parental leave"]),
    ("A P1 is open for five hours. When was the first reply due and what happens now?",
     "Within 15 minutes. The support lead informs the head of engineering and posts updates every 30 minutes.",
     "customer-support-playbook.md", ["Priority levels", "Escalation"]),
    ("May I work from home with a laptop whose screen lock I switched off?",
     "Working from home is allowed up to 3 days a week, but the guide says the screen locks after 5 minutes.",
     "it-and-security-guide.html", ["Working remotely", "Laptops"]),
]


def handbook() -> list[dict]:
    out = []
    for name in ("questions", "adaptive_cases", "casual_cases"):
        for line in (SAMPLES / f"{name}.jsonl").read_text().splitlines():
            q = json.loads(line)
            kind = q.get("kind", "formal").removesuffix("_2")
            if "doc" not in q:
                kind = "no_answer"
            out.append({"kind": kind, "question": q["question"], "answer": q.get("answer"),
                        "doc": q.get("doc"), "places": [q["place"]] if "place" in q else []})
    out += [{"kind": "multi_place", "question": q, "answer": a, "doc": d, "places": p} for q, a, d, p in MULTI]
    return [{"collection": "handbook", "review": "author only", **q} for q in out]


def squad(path: str, n: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    articles = sorted(json.loads(Path(path).read_text())["data"], key=lambda a: a["title"])
    corpus, yes, no = [], [], []
    for a in rng.sample(articles, ARTICLES):
        for i, p in enumerate(a["paragraphs"]):
            doc = f"squad:{a['title']}:{i}"
            corpus.append({"id": doc, "title": a["title"].replace("_", " "), "text": p["context"]})
            for q in p["qas"]:
                answer = None if q["is_impossible"] else q["answers"][0]["text"]
                kind = "no_answer" if answer is None else "numeric" if re.search(r"\d", answer) else "fact"
                (no if answer is None else yes).append({
                    "collection": "eval_squad", "review": "crowd workers", "kind": kind,
                    "question": q["question"].strip(), "answer": answer, "doc": None if answer is None else doc,
                    "places": []})
    return corpus, rng.sample(yes, n - n // 2) + rng.sample(no, n // 2)


def main():
    mine = handbook()
    corpus, theirs = squad(sys.argv[1], TOTAL - len(mine))
    out = SAMPLES / "eval"
    out.mkdir(exist_ok=True)
    rows = [{"id": f"case-{i:03d}", **q} for i, q in enumerate(mine + theirs, start=1)]
    (out / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "squad_corpus.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in corpus))
    print(len(rows), "cases,", len(corpus), "SQuAD paragraphs")


if __name__ == "__main__":
    main()
