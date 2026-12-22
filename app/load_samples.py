"""Loads samples/ as the public "handbook" collection.

    python -m app.load_samples            # into DATABASE_URL, safe to run again
"""
import sys
from pathlib import Path

from . import cache
from .config import settings
from .db import close_pool, open_pool
from .ingest import ingest_sections
from .parsing import SUPPORTED, parse

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
COLLECTION = "handbook"


def load(strategy: str | None = None) -> int:
    total = 0
    for path in sorted(p for p in SAMPLES.iterdir() if p.suffix in SUPPORTED):
        parsed = parse(path.name, path.read_bytes())
        # the file name is the document id, which is what samples/questions.jsonl refers to
        total += ingest_sections(
            path.name, parsed, strategy or settings.default_strategy, COLLECTION, source=path.name
        )
    cache.clear_collection(COLLECTION)
    return total


if __name__ == "__main__":
    open_pool()
    try:
        print(f"{load()} chunks in the {COLLECTION} collection", file=sys.stderr)
    finally:
        close_pool()
