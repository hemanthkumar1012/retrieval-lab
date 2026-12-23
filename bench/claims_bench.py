"""How much does the claim checker (app/verify.py) catch, and how often is it wrong?

    python -m bench.claims_bench

No language model and no database. True sentences come from two places: the answer key of the handbook,
which is worded differently from the documents, and sentences copied from the SQuAD paragraphs in
samples/eval. Each true sentence is then damaged in one known way. These are simulated mistakes, not
mistakes a model made, so the rates say what kinds of error the checks can see, not how often a real
answer is wrong.
"""
import json
import random
import re
from pathlib import Path

from tabulate import tabulate

from app.chunking import sentences
from app.load_samples import SAMPLES
from app.parsing import parse
from app.verify import check

RESULTS = Path(__file__).parent / "results"
SEED = 5


def handbook_pairs() -> list[tuple[str, str]]:
    places = {}
    for path in SAMPLES.iterdir():
        if path.suffix in (".pdf", ".docx", ".html", ".md"):
            for s in parse(path.name, path.read_bytes()).sections:
                places[path.name, s.page or s.heading] = f"{s.heading or ''}\n{s.text}"
    rows = [json.loads(line) for line in (SAMPLES / "questions.jsonl").read_text().splitlines()]
    return [(q["answer"].rstrip("."), places[q["doc"], q["place"]]) for q in rows if q["answer"]]


def squad_pairs(n: int, rng) -> list[tuple[str, str]]:
    rows = [json.loads(line) for line in (SAMPLES / "eval/squad_corpus.jsonl").read_text().splitlines()]
    out = [(s.rstrip("."), r["text"]) for r in rows for s in sentences(r["text"])
           if 40 < len(s) < 250 and re.search(r"\d", s) and "[" not in s]
    return rng.sample(out, n)


def change_number(text: str, rng) -> str | None:
    found = list(re.finditer(r"\d[\d,]*", text))
    if not found:
        return None
    m = rng.choice(found)
    value = int(m.group().replace(",", ""))
    return text[:m.start()] + str(value + rng.choice([1, 2, 5, 10])) + text[m.end():]


def negate(text: str, rng) -> str | None:
    for a, b in ((" is ", " is not "), (" are ", " are not "), (" was ", " was not "),
                 (" were ", " were not "), (" must ", " need not "), (" can ", " cannot ")):
        if a in text:
            return text.replace(a, b, 1)
    return None


def measure(pairs, rng) -> dict:
    others = [p for _, p in pairs]
    sets = {"true sentence": [], "number changed": [], "wrong passage cited": [], "no citation": [],
            "citation that does not exist": [], "sentence from another document": [], "meaning reversed": []}
    for text, passage in pairs:
        wrong = rng.choice([p for p in others if p != passage])
        stranger = rng.choice([t for t, p in pairs if p != passage])
        both = [passage, wrong]
        sets["true sentence"].append((f"{text} [1].", both))
        sets["wrong passage cited"].append((f"{text} [2].", both))
        sets["no citation"].append((f"{text}.", both))
        sets["citation that does not exist"].append((f"{text} [3].", both))
        sets["sentence from another document"].append((f"{stranger} [1].", both))
        for name, damage in (("number changed", change_number), ("meaning reversed", negate)):
            if damaged := damage(text, rng):
                sets[name].append((f"{damaged} [1].", both))
    return {name: {"n": len(rows), "flagged": sum(any(c.problem for c in check(a, p)) for a, p in rows)}
            for name, rows in sets.items()}


def main():
    rng = random.Random(SEED)
    out = {"handbook answers": measure(handbook_pairs(), rng),
           "SQuAD sentences": measure(squad_pairs(300, rng), rng)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "claims.json").write_text(json.dumps(out, indent=2))
    names = list(next(iter(out.values())))
    text = tabulate([[n, *(f"{o[n]['flagged']} of {o[n]['n']} ({o[n]['flagged'] / o[n]['n']:.0%})"
                           for o in out.values())] for n in names],
                    headers=["sentence", *(f"flagged, {k}" for k in out)], tablefmt="github")
    (RESULTS / "claims.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
