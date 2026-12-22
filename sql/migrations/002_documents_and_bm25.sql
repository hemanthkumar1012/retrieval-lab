-- Upgrades a database created before document upload and BM25 existed. Run once in the Supabase SQL
-- editor. New databases only need init.sql. It only adds things, so the previous version of the app
-- keeps working on the migrated database, and it is safe to run again.
BEGIN;

ALTER TABLE documents ADD COLUMN IF NOT EXISTS collection TEXT NOT NULL DEFAULT 'scifact';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS pages INT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE documents ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS collection TEXT NOT NULL DEFAULT 'scifact';
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page INT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section TEXT;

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

ALTER TABLE chunk_terms   ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunk_lengths ENABLE ROW LEVEL SECURITY;

-- index the chunks that are already stored
INSERT INTO chunk_lengths (chunk_id, collection, strategy, n_terms)
SELECT c.id, c.collection, c.strategy, coalesce(sum(cardinality(t.positions)), 0)
FROM chunks c LEFT JOIN LATERAL unnest(c.tsv) t ON true
GROUP BY c.id
ON CONFLICT DO NOTHING;

INSERT INTO chunk_terms (collection, strategy, term, chunk_id, tf, chunk_len)
SELECT c.collection, c.strategy, t.lexeme, c.id, cardinality(t.positions), l.n_terms
FROM chunks c JOIN chunk_lengths l ON l.chunk_id = c.id CROSS JOIN LATERAL unnest(c.tsv) t
ON CONFLICT DO NOTHING;

COMMIT;
