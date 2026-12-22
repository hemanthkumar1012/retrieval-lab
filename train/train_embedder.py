"""Fine-tunes the embedding model on SciFact's training split and exports it for the API.

    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r train/requirements.txt
    python -m train.train_embedder

Writes models/<name>/ (int8 ONNX, tokenizer) and train/runs/<name>.json with everything needed to
repeat the run: settings, seed, library versions, leakage report, data hash, loss and validation score per epoch.

The test split is read for one purpose, removing leaks (train/data.py). It is never scored here. The epoch
is picked on validation queries taken from the training split. bench/beir_bench.py does the test scoring,
through the app, once.

Loss: each query must pick its own document among all documents of the batch, hard negatives included
(cross-entropy over cosine similarity / temperature). A document that also answers another query of the
batch is masked out for that query.

SciFact is CC BY-NC 2.0, so treat a model trained on it as non-commercial.
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from bench.metrics import ndcg_at_k, recall_at_k

from .data import BM25, hard_negatives, remove_leaks, split

ROOT = Path(__file__).resolve().parent.parent
BASE = "BAAI/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "


def load():
    from datasets import load_dataset

    corpus = {str(d["_id"]): f"{d['title']}. {d['text']}"
              for d in load_dataset("BeIR/scifact", "corpus", split="corpus")}
    text = {str(q["_id"]): q["text"] for q in load_dataset("BeIR/scifact", "queries", split="queries")}
    answers = {}
    for part in ("train", "test"):
        answers[part] = defaultdict(set)
        for r in load_dataset("BeIR/scifact-qrels", split=part):
            if r["score"] > 0:
                answers[part][str(r["query-id"])].add(str(r["corpus-id"]))
    return corpus, text, answers["train"], answers["test"]


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def encode(model, tokenizer, texts, max_length: int):
    import torch

    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return torch.nn.functional.normalize(model(**batch).last_hidden_state[:, 0], dim=-1)


def encode_all(model, tokenizer, texts, max_length: int, batch: int = 32) -> np.ndarray:
    import torch

    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            for i, v in zip(idx, encode(model, tokenizer, [texts[i] for i in idx], max_length).numpy(), strict=True):
                out[i] = v
    return np.stack(out)


def score(query_vecs, doc_vecs, query_ids, doc_ids, answers) -> dict:
    ndcg, recall = [], []
    for q, sims in zip(query_ids, query_vecs @ doc_vecs.T, strict=True):
        top = [doc_ids[i] for i in np.argsort(-sims, kind="stable")[:10]]
        rel = dict.fromkeys(answers[q], 1)
        ndcg.append(ndcg_at_k(top, rel, 10))
        recall.append(recall_at_k(top, rel, 10))
    return {"ndcg10": round(float(np.mean(ndcg)), 4), "recall10": round(float(np.mean(recall)), 4)}


def export(folder: Path, name: str) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = ROOT / "models" / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["optimum-cli", "export", "onnx", "--model", str(folder), "--task", "feature-extraction",
                        "--library-name", "transformers", "--opset", "17", tmp], check=True)
        shutil.copy(folder / "tokenizer.json", out / "tokenizer.json")
        quantize_dynamic(Path(tmp) / "model.onnx", out / "model.onnx", weight_type=QuantType.QInt8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="bge-small-scifact")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--negatives", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=0.02)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--validation", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--steps", type=int, default=None, help="stop each epoch early, to try the script")
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    started = time.time()
    seed_everything(args.seed)
    corpus, text, train_answers, test_answers = load()
    clean = remove_leaks(train_answers, test_answers, text)
    train_pairs, val_pairs = split(clean.pairs, args.validation, args.seed)
    val_queries = sorted({q for q, _ in val_pairs})
    rows = hard_negatives(train_pairs, text, BM25(corpus), train_answers, args.negatives, args.seed)
    test_docs = set().union(*test_answers.values())
    log = {
        "name": args.name, "base": BASE, "settings": vars(args), "threads": torch.get_num_threads(),
        "versions": {p: version(p) for p in ("torch", "transformers", "optimum", "onnxruntime", "datasets")},
        "leakage": {**clean.report,
                    "test_answers_used_as_a_hard_negative": sum(n in test_docs for _, _, ns in rows for n in ns)},
        "pairs": {"train": len(train_pairs), "validation": len(val_pairs), "validation_queries": len(val_queries)},
        "data_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(), "epochs": [],
    }
    print(json.dumps(log, indent=1), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModel.from_pretrained(BASE)
    doc_ids = sorted(corpus)

    def validate() -> dict:
        docs = encode_all(model, tokenizer, [corpus[d] for d in doc_ids], args.max_length)
        qs = encode_all(model, tokenizer, [PREFIX + text[q] for q in val_queries], args.max_length)
        return score(qs, docs, val_queries, doc_ids, train_answers)

    def record(entry):
        log["epochs"].append(entry)
        print(json.dumps(entry), flush=True)

    record({"epoch": 0, "validation": validate()})
    steps = math.ceil(len(rows) / args.batch)
    steps = min(steps, args.steps or steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps * args.epochs // 10, steps * args.epochs)
    best, best_dir = None, Path(tempfile.mkdtemp())
    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(rows)
        model.train()
        losses = []
        for s in range(steps):
            batch = rows[s * args.batch:(s + 1) * args.batch]
            docs = [d for _, d, _ in batch] + [n for _, _, ns in batch for n in ns]
            q = encode(model, tokenizer, [PREFIX + text[b[0]] for b in batch], args.max_length)
            d = encode(model, tokenizer, [corpus[x] for x in docs], args.max_length)
            sims = q @ d.T / args.temperature
            also_right = torch.tensor([[j != i and x in train_answers[b[0]] for j, x in enumerate(docs)]
                                       for i, b in enumerate(batch)])
            loss = torch.nn.functional.cross_entropy(sims.masked_fill(also_right, -1e4),
                                                     torch.arange(len(batch)))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        entry = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "validation": validate(),
                 "minutes": round((time.time() - started) / 60, 1)}
        record(entry)
        if best is None or entry["validation"]["ndcg10"] > best["validation"]["ndcg10"]:
            best = entry
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
    log["picked_epoch"] = best["epoch"]

    # the model as the API runs it, against the one that was trained
    out = export(best_dir, args.name)
    os.environ["MODELS_DIR"], os.environ["EMBED_MODEL"] = str(ROOT / "models"), args.name
    from app import embeddings

    model = AutoModel.from_pretrained(best_dir)
    sample = [corpus[d] for d in doc_ids[:300]]
    a, b = encode_all(model, tokenizer, sample, embeddings.MAX_LENGTH), embeddings.embed_docs(sample)
    cosine = (a * b).sum(axis=1)
    docs = embeddings.embed_docs([corpus[d] for d in doc_ids])
    qs = embeddings.embed_queries([text[q] for q in val_queries])
    log["export"] = {
        "dimension": int(b.shape[1]), "megabytes": round((out / "model.onnx").stat().st_size / 1e6, 1),
        "cosine_to_fp32_mean": round(float(cosine.mean()), 4), "cosine_to_fp32_min": round(float(cosine.min()), 4),
        "validation_int8": score(qs, docs, val_queries, doc_ids, train_answers),
        "sha256": hashlib.sha256((out / "model.onnx").read_bytes()).hexdigest()}
    log["minutes"] = round((time.time() - started) / 60, 1)
    runs = ROOT / "train" / "runs"
    runs.mkdir(exist_ok=True)
    (runs / f"{args.name}.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({k: log[k] for k in ("picked_epoch", "export", "minutes")}, indent=1))
    if cosine.mean() < 0.97:
        sys.exit("the exported model drifted too far from the trained one")


if __name__ == "__main__":
    main()
