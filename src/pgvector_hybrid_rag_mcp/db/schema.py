"""Relational + pgvector schema management and index introspection."""

from __future__ import annotations

import psycopg

from pgvector_hybrid_rag_mcp.config import ALLOWED_FTS_CONFIGS


def ensure_schema(conn: psycopg.Connection, embed_dim: int = 384) -> None:
    """Idempotently create collections, documents, chunks tables and all required indexes."""
    if embed_dim <= 0:
        raise ValueError(f"embed_dim must be positive, got {embed_dim}")
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS collections (
                name TEXT PRIMARY KEY,
                fts_config TEXT NOT NULL DEFAULT 'portuguese',
                embed_model TEXT NOT NULL,
                embed_dim INTEGER NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id BIGSERIAL PRIMARY KEY,
                collection TEXT NOT NULL REFERENCES collections(name) ON DELETE CASCADE,
                rel_path TEXT NOT NULL,
                folder TEXT NOT NULL,
                title TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                mtime DOUBLE PRECISION NOT NULL,
                char_len INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                frontmatter JSONB NOT NULL DEFAULT '{}'::jsonb,
                tags TEXT[] NOT NULL DEFAULT '{}'::text[],
                indexed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (collection, rel_path)
            );
            """
        )
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                collection TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                folder TEXT NOT NULL,
                section TEXT NOT NULL,
                heading_path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                char_len INTEGER NOT NULL,
                content TEXT NOT NULL,
                search_text TEXT NOT NULL,
                tsv TSVECTOR NOT NULL,
                embedding VECTOR({int(embed_dim)}) NOT NULL
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING gin (tsv);")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_search_trgm "
            "ON chunks USING gin (search_text gin_trgm_ops);"
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_hnsw
            ON chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_collection_folder "
            "ON chunks (collection, folder);"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_documents_tags ON documents USING gin (tags);")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_frontmatter "
            "ON documents USING gin (frontmatter jsonb_path_ops);"
        )
    conn.commit()


def upsert_collection_meta(
    conn: psycopg.Connection,
    name: str,
    fts_config: str,
    embed_model: str,
    embed_dim: int,
    rebuild: bool = False,
) -> None:
    """Register or validate collection metadata, blocking accidental model/dim mixing."""
    if fts_config not in ALLOWED_FTS_CONFIGS:
        raise ValueError(f"Unsupported fts_config: {fts_config!r}")
    with conn.cursor() as cur:
        cur.execute(
            "SELECT fts_config, embed_model, embed_dim FROM collections WHERE name = %s;",
            (name,),
        )
        row = cur.fetchone()
        if row is not None:
            existing_fts, existing_model, existing_dim = row
            mismatch = (
                existing_model != embed_model
                or int(existing_dim) != int(embed_dim)
                or existing_fts != fts_config
            )
            if mismatch and not rebuild:
                raise ValueError(
                    f"Collection {name!r} metadata mismatch: "
                    f"stored=(fts={existing_fts}, model={existing_model}, dim={existing_dim}) vs "
                    f"requested=(fts={fts_config}, model={embed_model}, dim={embed_dim}). "
                    "Pass --rebuild to reindex the collection cleanly."
                )
            if rebuild:
                cur.execute("DELETE FROM documents WHERE collection = %s;", (name,))
        cur.execute(
            """
            INSERT INTO collections (name, fts_config, embed_model, embed_dim, updated_at)
            VALUES (%s, %s, %s, %s, now())
            ON CONFLICT (name) DO UPDATE SET
                fts_config = EXCLUDED.fts_config,
                embed_model = EXCLUDED.embed_model,
                embed_dim = EXCLUDED.embed_dim,
                updated_at = now();
            """,
            (name, fts_config, embed_model, int(embed_dim)),
        )
    conn.commit()


def measure_index_sizes(conn: psycopg.Connection) -> dict[str, dict[str, object]]:
    """Return relation sizes for the core tables and indexes."""
    objects = [
        "documents",
        "chunks",
        "idx_chunks_tsv",
        "idx_chunks_search_trgm",
        "idx_chunks_hnsw",
        "idx_chunks_collection_folder",
        "idx_documents_tags",
        "idx_documents_frontmatter",
    ]
    sizes: dict[str, dict[str, object]] = {}
    with conn.cursor() as cur:
        for obj in objects:
            cur.execute("SELECT to_regclass(%s);", (f"public.{obj}",))
            row = cur.fetchone()
            if row is None or row[0] is None:
                continue
            cur.execute(
                "SELECT pg_relation_size(%s), pg_size_pretty(pg_relation_size(%s));",
                (f"public.{obj}", f"public.{obj}"),
            )
            size_row = cur.fetchone()
            if size_row is not None:
                sizes[obj] = {"bytes": int(size_row[0]), "pretty": str(size_row[1])}
    conn.rollback()
    return sizes
