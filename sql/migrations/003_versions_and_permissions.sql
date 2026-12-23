-- Upgrades a database for document versions, permissions and corpus revisions. Run once, before deploying
-- the version that needs it. It only adds things: the previous version of the app keeps working on the
-- migrated database, and running it twice does no harm.
--
-- Going back: deploy the previous version. The new columns and tables can stay.
BEGIN;

ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS version INT NOT NULL DEFAULT 1;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS allowed_groups TEXT[];
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS chunk_key TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS index_version TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS parent TEXT;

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

ALTER TABLE corpus_revisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE api_keys         ENABLE ROW LEVEL SECURITY;

INSERT INTO corpus_revisions (collection) SELECT DISTINCT collection FROM documents ON CONFLICT DO NOTHING;

COMMIT;
