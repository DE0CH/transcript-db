CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    harness TEXT NOT NULL DEFAULT 'unknown',
    host TEXT,
    state TEXT NOT NULL DEFAULT 'archive',
    date TEXT,
    first_ts TIMESTAMPTZ,
    last_ts TIMESTAMPTZ,
    cwd TEXT,
    model TEXT,
    dir TEXT,
    meta JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions (updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_state ON sessions (state);
CREATE INDEX IF NOT EXISTS idx_sessions_harness ON sessions (harness);

CREATE TABLE IF NOT EXISTS files (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    filename TEXT NOT NULL,
    format TEXT NOT NULL,
    s3_key TEXT NOT NULL,
    byte_size BIGINT NOT NULL DEFAULT 0,
    sha256 TEXT,
    chunk_count INT NOT NULL DEFAULT 0,
    note TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (session_id, filename)
);

CREATE INDEX IF NOT EXISTS idx_files_session ON files (session_id);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    file_id BIGINT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    kind TEXT NOT NULL,
    line_from INT NOT NULL,
    line_to INT NOT NULL,
    ts TEXT,
    date TEXT,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    tsv TSVECTOR NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_session_line ON chunks (session_id, line_from, id);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks (file_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks (content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_date_kind ON chunks (date, kind);

CREATE TABLE IF NOT EXISTS seen_uuids (
    uuid TEXT PRIMARY KEY,
    session_id TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_seen_uuids_session ON seen_uuids (session_id);

CREATE TABLE IF NOT EXISTS embeddings (
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    vec HALFVEC(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (content_hash, model)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
    ON embeddings USING hnsw (vec halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS embed_jobs (
    content_hash TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    locked_until TIMESTAMPTZ,
    attempts INT NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_embed_jobs_ready ON embed_jobs (locked_until NULLS FIRST, attempts);
