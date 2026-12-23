"""Does each sentence of an answer rest on the passages it cites? Optional (VERIFY_CLAIMS=true).

These are plain checks, not another language model:

    uncited        neither the sentence nor the next one cites anything
    bad_citation   it cites a passage number that was not given to the model
    number         it contains a number or code that is not in the passages it cites
    few_words      most of its words do not occur in the passages it cites

They catch invented figures and citations of the wrong passage. They do not understand meaning: a
sentence that turns "allowed" into "not allowed" passes, and a correct calculation is flagged
because its result is written nowhere. bench/claims_bench.py measures both.

The whole answer has to be read before the first word can be sent, so switching this on means the
page shows nothing until the model has finished.
"""

import re
from dataclasses import dataclass

from .chunking import sentences

MARK = " (not confirmed by the cited passage)"
MIN_WORDS_FOUND = 0.4

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_NUMBER = re.compile(r"(?<![\w.])[A-Za-z]{0,8}-?\d[\d,]*(?:\.\d+)?%?")
_NOT_AN_END = re.compile(r"\b(?:Rs|No|Dr|Mr|Ms|St|vs|e\.g|i\.e)\.$")
_WORD = re.compile(r"[a-z]{3,}")
_COMMON = set(
    "the and for are was were you your they them their this that these those with from into than then "
    "have has had not but can may must will would should could does did been being its per any all each "
    "only also when where which who what how why there here about after before over "
    "under more most such while during within "
    "according based provided documents document passages passage states says".split()
)
_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


@dataclass(frozen=True)
class Claim:
    text: str
    cited: tuple[int, ...]
    problem: str | None


def _stem(word: str) -> str:
    for end in ("ations", "ation", "ings", "ing", "edly", "ies", "ied", "ed", "es", "s", "ly", "e"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            return word[: -len(end)]
    return word


def _numbers(text: str) -> set[str]:
    found = {m.group().replace(",", "").rstrip(".%").lower() for m in _NUMBER.finditer(text)}
    return found | {_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS}


def _words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if w not in _COMMON}


def _digits_only(text: str) -> set[str]:
    # "two" in an answer may be "2" in the passage, but a missing "two" alone proves nothing
    return {m.group().replace(",", "").rstrip(".%").lower() for m in _NUMBER.finditer(text)}


def split_claims(answer: str) -> list[str]:
    out: list[str] = []
    for line in answer.splitlines():
        for s in sentences(line.strip().lstrip("-*• ")):
            # "Rs. 500" is not the end of a sentence, and a lone "[2]" belongs to the one before
            if out and (_NOT_AN_END.search(out[-1]) or not _CITE.sub("", s).strip(" .")):
                out[-1] += " " + s
            else:
                out.append(s)
    return [s for s in out if re.search(r"\w", _CITE.sub("", s))]


def check(answer: str, passages: list[str]) -> list[Claim]:
    texts = split_claims(answer)
    citations = [tuple(int(n) for m in _CITE.finditer(t) for n in m[1].split(",")) for t in texts]
    claims = []
    for i, text in enumerate(texts):
        # "It is stuck. Restart it [1]." One citation often covers the sentence before it as well.
        cited = citations[i] or (citations[i + 1] if i + 1 < len(texts) else ())
        claims.append(Claim(text, cited, _problem(_CITE.sub(" ", text), cited, passages)))
    return claims


def _problem(text: str, cited: tuple[int, ...], passages: list[str]) -> str | None:
    if not cited:
        return "uncited"
    if any(not 1 <= n <= len(passages) for n in cited):
        return "bad_citation"
    source = " ".join(passages[n - 1] for n in cited)
    if _digits_only(text) - _numbers(source):
        return "number"
    words = _words(text)
    if len(words) >= 3 and len(words & _words(source)) / len(words) < MIN_WORDS_FOUND:
        return "few_words"
    return None


def annotate(answer: str, claims: list[Claim]) -> str:
    """The answer with a note behind each sentence that failed a check. Layout is kept."""
    out, at = [], 0
    for c in claims:
        if c.problem is None:
            continue
        # joined sentences may have had a line break between them, so look for the last part
        tail = c.text.rsplit(" ", 1)[-1]
        start = answer.find(c.text, at)
        end = start + len(c.text) if start >= 0 else answer.find(tail, at) + len(tail)
        out.append(answer[at:end] + MARK)
        at = end
    return "".join(out) + answer[at:]
