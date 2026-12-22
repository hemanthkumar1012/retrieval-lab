CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id         TEXT PRIMARY KEY,
    title      TEXT,
    source     TEXT,
    -- a set of documents searched together: 'scifact', 'handbook', or a visitor's private 'ws_...'
    collection TEXT NOT NULL DEFAULT 'scifact',
    pages      INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ,             -- NULL for permanent documents, set on visitor uploads
    content_hash   TEXT,
    version        INT NOT NULL DEFAULT 1,
    allowed_groups TEXT[]               -- NULL: everyone who may search the collection
);

-- one row per chunk; `strategy` lets several chunkings of the same corpus
-- live side by side so they can be benchmarked against each other
CREATE TABLE IF NOT EXISTS chunks (
    id        BIGSERIAL PRIMARY KEY,
    doc_id    TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    strategy  TEXT NOT NULL,
    idx       INT  NOT NULL,
    text      TEXT NOT NULL,
    tsv       TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    embedding VECTOR(384),
    collection TEXT NOT NULL DEFAULT 'scifact',
    page       INT,                     -- where the chunk came from, for citations
    section    TEXT,
    chunk_key     TEXT,                 -- same text in the same place keeps its key and its row
    index_version TEXT,                 -- embedding model, text preparation and chunker
    parent        TEXT                  -- the larger passage around a small chunk (parent_child)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_strategy_idx ON chunks (strategy);
CREATE INDEX IF NOT EXISTS chunks_emb_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_collection_idx ON chunks (collection, strategy);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS documents_collection_idx ON documents (collection);
CREATE INDEX IF NOT EXISTS documents_expires_idx ON documents (expires_at) WHERE expires_at IS NOT NULL;

-- BM25 needs three numbers Postgres full-text ranking does not keep: how often a term occurs in a
-- chunk, how many chunks contain it, and how long each chunk is. This is a small inverted index
-- holding them. The terms come from the same tsvector, so stemming and stop words match.
CREATE TABLE IF NOT EXISTS chunk_terms (
    collection TEXT   NOT NULL,
    strategy   TEXT   NOT NULL,
    term       TEXT   NOT NULL,
    chunk_id   BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    tf         INT    NOT NULL,
    chunk_len  INT    NOT NULL,         -- repeated here so scoring never has to visit chunks
    PRIMARY KEY (collection, strategy, term, chunk_id) INCLUDE (tf, chunk_len)
);
CREATE INDEX IF NOT EXISTS chunk_terms_chunk_idx ON chunk_terms (chunk_id);

CREATE TABLE IF NOT EXISTS chunk_lengths (
    chunk_id   BIGINT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    collection TEXT NOT NULL,
    strategy   TEXT NOT NULL,
    n_terms    INT  NOT NULL
);
CREATE INDEX IF NOT EXISTS chunk_lengths_scope_idx ON chunk_lengths (collection, strategy) INCLUDE (n_terms);

-- Filled by a trigger so no write path can forget it. Deletes follow through the foreign keys.
CREATE OR REPLACE FUNCTION index_chunk_terms() RETURNS trigger LANGUAGE plpgsql
    SET search_path FROM CURRENT AS $$
DECLARE
    total INT;
BEGIN
    SELECT coalesce(sum(cardinality(positions)), 0) INTO total FROM unnest(NEW.tsv);
    INSERT INTO chunk_lengths (chunk_id, collection, strategy, n_terms)
    VALUES (NEW.id, NEW.collection, NEW.strategy, total);
    INSERT INTO chunk_terms (collection, strategy, term, chunk_id, tf, chunk_len)
    SELECT NEW.collection, NEW.strategy, lexeme, NEW.id, cardinality(positions), total
    FROM unnest(NEW.tsv);
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER chunks_index_terms AFTER INSERT ON chunks
    FOR EACH ROW EXECUTE FUNCTION index_chunk_terms();

-- ---- versions, permissions and revisions (migration 003)
CREATE TABLE IF NOT EXISTS corpus_revisions (
    collection TEXT PRIMARY KEY,
    revision   BIGINT NOT NULL DEFAULT 1
);

-- Goes up in the same transaction as any change to a collection's documents: new, replaced, deleted,
-- expired, or shared with other people. Cached answers carry the revision they were built from, so an
-- answer written while its document was being changed can never be served afterwards. A trigger does it,
-- so it also covers writers that know nothing about revisions.
CREATE OR REPLACE FUNCTION bump_corpus_revision() RETURNS trigger LANGUAGE plpgsql
    SET search_path FROM CURRENT AS $$
BEGIN
    INSERT INTO corpus_revisions (collection)
    SELECT DISTINCT collection FROM changed ORDER BY collection
    ON CONFLICT (collection) DO UPDATE SET revision = corpus_revisions.revision + 1;
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER documents_revision_insert AFTER INSERT ON documents
    REFERENCING NEW TABLE AS changed FOR EACH STATEMENT EXECUTE FUNCTION bump_corpus_revision();
CREATE OR REPLACE TRIGGER documents_revision_update AFTER UPDATE ON documents
    REFERENCING NEW TABLE AS changed FOR EACH STATEMENT EXECUTE FUNCTION bump_corpus_revision();
CREATE OR REPLACE TRIGGER documents_revision_delete AFTER DELETE ON documents
    REFERENCING OLD TABLE AS changed FOR EACH STATEMENT EXECUTE FUNCTION bump_corpus_revision();

-- Used only with AUTH_ENABLED=true. The key itself is never stored.
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash   TEXT PRIMARY KEY,
    tenant     TEXT NOT NULL,
    name       TEXT NOT NULL,
    groups     TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at TIMESTAMPTZ
);

-- Semantic cache and rate-limit counters, used when REDIS_URL is not set (serverless deploys).
CREATE TABLE IF NOT EXISTS semantic_cache (
    id         BIGSERIAL PRIMARY KEY,
    scope      TEXT NOT NULL,          -- "<tenant>|<collection>|<strategy>|<mode>": never crosses any of them
    query      TEXT NOT NULL,
    embedding  VECTOR(384) NOT NULL,
    payload    JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS semantic_cache_scope_idx ON semantic_cache (scope, created_at DESC);

CREATE TABLE IF NOT EXISTS rate_limits (
    key    TEXT   NOT NULL,
    bucket BIGINT NOT NULL,            -- unix time // window
    n      INT    NOT NULL DEFAULT 0,
    PRIMARY KEY (key, bucket)
);

-- Supabase serves every table in the public schema over its REST API with the anon
-- key. With RLS enabled and no policies, those roles can read and write nothing. The
-- backend connects as the database owner, which is unaffected, and so is plain Postgres.
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks    ENABLE ROW LEVEL SECURITY;
ALTER TABLE corpus_revisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE api_keys         ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunk_terms   ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunk_lengths ENABLE ROW LEVEL SECURITY;
ALTER TABLE semantic_cache ENABLE ROW LEVEL SECURITY;
ALTER TABLE rate_limits    ENABLE ROW LEVEL SECURITY;
