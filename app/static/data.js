// Measured results, copied from the bench workflow runs described in the README.
// BEIR SciFact test split, 300 queries, int8 ONNX models, recursive_256 chunking,
// GitHub-hosted runner (two shared cores). Run to run the numbers move by about 0.005.

export const RUN_NOTE = "BEIR SciFact test, 300 queries, recursive_256, int8 ONNX models, GitHub runner";

export const MODES = [
  { id: "dense", name: "Meaning", color: "var(--dense)", ndcg: 0.697, recall5: 0.744, recall10: 0.810, mrr: 0.670, p50: 7 },
  { id: "ts_rank", name: "Keywords, before", color: "var(--line-strong)", ndcg: 0.421, recall5: 0.498, recall10: 0.579, mrr: 0.373, p50: 54 },
  { id: "bm25", name: "Keywords, BM25", color: "var(--lexical)", ndcg: 0.694, recall5: 0.755, recall10: 0.815, mrr: 0.660, p50: 6 },
  { id: "hybrid", name: "Hybrid", color: "var(--fusion)", ndcg: 0.711, recall5: 0.771, recall10: 0.830, mrr: 0.679, p50: 12 },
  { id: "hybrid_rerank", name: "Hybrid + rerank", color: "var(--rerank)", ndcg: 0.706, recall5: 0.781, recall10: 0.833, mrr: 0.673, p50: 705 },
];

export const METRICS = [
  { key: "ndcg", label: "nDCG@10" },
  { key: "recall5", label: "Recall@5" },
  { key: "recall10", label: "Recall@10" },
  { key: "mrr", label: "MRR@10" },
];

// nDCG@10 of hybrid search as the weight of the keyword list in rank fusion changes (vector list = 1),
// with the old Postgres ts_rank_cd scoring and with BM25
export const WEIGHT_SWEEP = [
  { weight: 1, bm25: 0.711, before: 0.627 },
  { weight: 0.5, bm25: 0.708, before: 0.657 },
  { weight: 0.25, bm25: 0.708, before: 0.680 },
  { weight: 0.1, bm25: 0.712, before: 0.704 },
];
export const DENSE_NDCG = 0.697;

// The sample handbook: 32 answerable and 16 unanswerable questions (bench/handbook_bench.py)
export const HANDBOOK = [
  { name: "Meaning", first: "91%", top3: "97%" },
  { name: "Keywords, before", first: "75–81%", top3: "94%" },
  { name: "Keywords, BM25", first: "88%", top3: "97%" },
  { name: "Hybrid", first: "88%", top3: "97%" },
  { name: "Hybrid + rerank", first: "97%", top3: "100%" },
];

// Semantic cache: share of paraphrases answered from cache, and share of different
// questions that wrongly hit, per cosine-similarity threshold.
export const CACHE = [
  { threshold: 0.80, hit: 100.0, wrong: 25.7 },
  { threshold: 0.85, hit: 100.0, wrong: 20.3 },
  { threshold: 0.88, hit: 100.0, wrong: 17.7 },
  { threshold: 0.90, hit: 100.0, wrong: 15.0 },
  { threshold: 0.92, hit: 100.0, wrong: 13.0 },
  { threshold: 0.94, hit: 99.2, wrong: 10.7 },
  { threshold: 0.96, hit: 96.2, wrong: 6.0 },
  { threshold: 0.98, hit: 55.7, wrong: 2.7 },
  { threshold: 0.99, hit: 8.6, wrong: 0.0 },
  { threshold: 0.995, hit: 1.3, wrong: 0.0 },
];
export const CACHE_DEFAULT = 0.96;

export const PARITY = {
  embedderCosine: 0.982,
  rerankerCorrelation: 0.995,
  embedderMb: 34,
  rerankerMb: 23,
};

// nDCG@10 by chunking strategy, from the first run, before BM25 replaced ts_rank_cd
export const CHUNKING = [
  { name: "recursive_256", dense: 0.695, rerank: 0.707 },
  { name: "fixed_256", dense: 0.702, rerank: 0.698 },
  { name: "sentence_256", dense: 0.687, rerank: 0.704 },
];
