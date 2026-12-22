# Evaluation set

500 questions. `cases.jsonl` says which document and place answers each one, or that nothing does.

| Source | Reviewed by | Licence |
|---|---|---|
| Handbook questions (`collection: handbook`) | their author only, **no second person yet** | MIT, like the repo |
| SQuAD 2.0 dev split (`collection: eval_squad`), with its paragraphs in `squad_corpus.jsonl` | crowd workers of the original dataset | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), Rajpurkar, Jia and Liang, 2018 |

Changes to the SQuAD part: a random sample of 12 articles, converted to one question per line.
`scripts/make_eval_set.py` rebuilds both files.
