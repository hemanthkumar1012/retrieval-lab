"""Two embedding models on the same questions: the difference per query, with a 95% bootstrap interval.

    python -m bench.beir_bench scifact                                   # the default model
    EMBED_MODEL=bge-small-scifact python -m bench.beir_bench scifact     # the other one, in its own index
    python -m bench.compare_models scifact bge-small-scifact
"""
import argparse
import json
import random
import statistics
from pathlib import Path

from tabulate import tabulate

RESULTS = Path(__file__).parent / "results"


def interval(differences: list[float], seed: int = 17, rounds: int = 5000) -> tuple[float, float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(differences, k=len(differences))) for _ in range(rounds))
    return statistics.fmean(differences), means[int(rounds * 0.025)], means[int(rounds * 0.975) - 1]


def compare(base: dict, other: dict, metric: str) -> list[list[str]]:
    rows = []
    for mode in base["runs"]:
        a = {r["q"]: r[metric] for r in base["runs"][mode]}
        b = {r["q"]: r[metric] for r in other["runs"][mode]}
        if set(a) != set(b):
            raise ValueError(f"{mode}: the two runs answered different questions")
        mean, low, high = interval([b[q] - a[q] for q in sorted(a)])
        verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
        rows.append([mode, f"{statistics.fmean(a.values()):.3f}", f"{statistics.fmean(b.values()):.3f}",
                     f"{mean:+.3f}", f"{low:+.3f} to {high:+.3f}", verdict])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("model")
    ap.add_argument("--base", default="bge-small-en-v1.5")
    ap.add_argument("--metric", default="ndcg10", choices=["ndcg10", "recall10", "mrr10"])
    args = ap.parse_args()
    base, other = (json.loads((RESULTS / f"beir_{args.dataset}_{m}.json").read_text())
                   for m in (args.base, args.model))
    text = (f"### {args.dataset}, {args.metric}: {args.model} against {args.base}\n\n"
            + tabulate(compare(base, other, args.metric), tablefmt="github", disable_numparse=True,
                       headers=["retrieval", "base", "new", "difference", "95% interval", ""]) + "\n")
    (RESULTS / f"compare_{args.dataset}_{args.model}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
