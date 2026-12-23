from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    # empty means the semantic cache and rate limits live in Postgres (serverless deploys)
    redis_url: str = ""
    db_pool_max: int = 8  # keep small (2-3) on serverless: every instance has its own pool

    # ONNX exports of BAAI/bge-small-en-v1.5 and cross-encoder/ms-marco-MiniLM-L-6-v2 (see
    # scripts/export_models.py). Empty means the models/ folder at the repo root.
    models_dir: str = ""
    embed_dim: int = 384
    embed_model: str = "bge-small-en-v1.5"  # folder in models/

    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    # sent as `reasoning_effort` when set ("low" keeps Gemini's thinking models quick).
    # Leave empty for endpoints that reject the field, such as OpenAI's chat models.
    llm_reasoning_effort: str = ""
    # seconds to wait for the next chunk from the model before giving up; must stay below the
    # platform's function limit so the page gets an error message instead of a dead stream
    llm_timeout_seconds: float = 40.0
    tavily_api_key: str = ""

    # cosine similarity above which a cached answer is reused. 0.96 reuses about 96% of
    # paraphrases and wrongly serves about 6% of distinct questions (bench/cache_bench.py);
    # the old 0.92 default wrongly served 12%.
    cache_threshold: float = 0.96
    cache_ttl_seconds: int = 3600

    default_strategy: str = "recursive_256"

    # "bm25" scores with the inverted index in chunk_terms. "ts_rank" is the older Postgres
    # full-text ranking, kept so the benchmark can show the difference.
    lexical_ranker: str = "bm25"
    bm25_k1: float = 1.2
    bm25_b: float = 0.75

    # weight of the keyword list in rank fusion (the vector list is 1.0). With BM25 every weight from
    # 0.1 to 1 scores the same on SciFact, so both lists count equally. ts_rank needs about 0.1.
    lexical_weight: float = 1.0

    # HNSW candidate list size per scan batch (pgvector hnsw.ef_search)
    hnsw_ef_search: int = 100
    # collections with fewer chunks than this are scanned exactly. All collections share one HNSW
    # index, so a ten-page upload would otherwise be searched through everyone else's neighbours.
    exact_scan_below: int = 2000

    # /ask refuses instead of answering when the best reranked passage scores below this
    # (cross-encoder logit). On the sample handbook -8 refuses no answerable question and stops 9 of
    # 16 unanswerable ones before any model call; the prompt handles the rest (bench/handbook_bench.py).
    min_rerank_score: float = -8.0
    # ...and none of the passages is close in meaning either. The cross-encoder scores slang such as
    # "is booze covered" near its minimum, the embedder does not. A wrong refusal is
    # worse than one extra model call, and the model can still decline, so this leans towards yes
    # (docs/upgrade-progress.md).
    min_dense_score: float = 0.50

    # Adaptive retrieval (app/adaptive.py): an extra mode="adaptive" that skips most reranking.
    # Off by default, and the other modes behave the same either way.
    adaptive_enabled: bool = False
    adaptive_short_query_terms: int = 2  # questions with this many words or fewer are always reranked
    # The lowest share of question words the shared first passage must contain, in steps of 0.1, at
    # which skipping the reranker cost at most one point of top-1 accuracy on 1,200 SQuAD 2.0 *train*
    # questions (docs/upgrade-progress.md).
    adaptive_min_coverage: float = 0.8
    adaptive_probe_depth: int = 3  # passages still scored when reranking is skipped
    adaptive_probe_margin: float = 1.0
    adaptive_rerank_depth: int = 20
    adaptive_rerank_budget_ms: float = 1500.0  # 0 means no limit

    # API keys, tenants and document permissions (app/auth.py). Off keeps the open demo: visitors get
    # private workspaces, and nobody has to log in.
    auth_enabled: bool = False
    max_tenant_docs: int = 1000

    # Checks each sentence of an answer against the passages it cites (app/verify.py) and marks the ones
    # that fail. The answer is then sent in one piece, after the model has finished.
    verify_claims: bool = False
    # When nothing relevant is found, ask the model once to reword the question and search again before
    # refusing (app/rewrite.py). Costs one short model call per would-be refusal.
    query_rewrite_enabled: bool = False

    # visitor uploads: private to a random workspace id and deleted after the TTL
    uploads_enabled: bool = True
    max_upload_mb: float = 4.0  # Vercel rejects request bodies above 4.5 MB
    max_upload_pages: int = 60
    max_upload_chunks: int = 250  # embedding time has to fit in one serverless request
    max_workspace_docs: int = 10
    max_private_chunks: int = 20000  # across all workspaces, protects a small database
    workspace_ttl_hours: int = 24
    uploads_per_minute: int = 6

    # public-deployment guards. Empty ADMIN_TOKEN leaves /ingest and DELETE /cache open (local dev).
    admin_token: str = ""
    rate_limit_per_minute: int = 30  # per client IP on /search and /ask; 0 disables
    cors_origins: str = ""  # comma-separated; only needed if a separate frontend calls the API

    @field_validator("embed_model")
    @classmethod
    def _empty_means_default(cls, value: str) -> str:
        return value or cls.model_fields["embed_model"].default


settings = Settings()
