"""Repository operations for documents, chunks, collection stats, and safe EXPLAIN."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import psycopg

from pgvector_hybrid_rag_mcp.config import ALLOWED_FTS_CONFIGS
from pgvector_hybrid_rag_mcp.core.chunker import _split_identifiers


@dataclass(frozen=True)
class PreparedChunk:
    chunk_id: str
    section: str
    heading_path: str
    chunk_index: int
    char_len: int
    content: str
    search_text: str
    embedding: list[float]
    header_text: str = ""


@dataclass(frozen=True)
class PreparedDocument:
    rel_path: str
    folder: str
    title: str
    sha256: str
    mtime: float
    char_len: int
    frontmatter: dict[str, Any]
    tags: list[str]
    chunks: list[PreparedChunk]


def get_document_hashes(conn: psycopg.Connection, collection: str) -> dict[str, str]:
    """Return ``{rel_path: sha256}`` for all indexed documents in ``collection``."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT rel_path, sha256 FROM documents WHERE collection = %s;",
            (collection,),
        )
        rows = cur.fetchall()
    conn.rollback()
    return {str(rel_path): str(sha) for rel_path, sha in rows}


def upsert_document_batch(
    conn: psycopg.Connection,
    collection: str,
    fts_config: str,
    batch: list[PreparedDocument],
) -> int:
    """Atomically upsert a batch of documents and replace their chunks in one transaction."""
    if not batch:
        return 0
    if fts_config not in ALLOWED_FTS_CONFIGS:
        raise ValueError(f"Unsupported fts_config: {fts_config!r}")

    total_chunks = 0
    with conn.cursor() as cur:
        for doc in batch:
            cur.execute(
                """
                INSERT INTO documents (
                    collection, rel_path, folder, title, sha256, mtime,
                    char_len, chunk_count, frontmatter, tags, indexed_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::text[], now())
                ON CONFLICT (collection, rel_path) DO UPDATE SET
                    folder = EXCLUDED.folder,
                    title = EXCLUDED.title,
                    sha256 = EXCLUDED.sha256,
                    mtime = EXCLUDED.mtime,
                    char_len = EXCLUDED.char_len,
                    chunk_count = EXCLUDED.chunk_count,
                    frontmatter = EXCLUDED.frontmatter,
                    tags = EXCLUDED.tags,
                    indexed_at = now()
                RETURNING id;
                """,
                (
                    collection,
                    doc.rel_path,
                    doc.folder,
                    doc.title,
                    doc.sha256,
                    doc.mtime,
                    doc.char_len,
                    len(doc.chunks),
                    json.dumps(doc.frontmatter, ensure_ascii=False, default=str),
                    doc.tags,
                ),
            )
            doc_row = cur.fetchone()
            if doc_row is None:
                raise RuntimeError(f"Failed to upsert document row for {doc.rel_path!r}")
            doc_id = int(doc_row[0])

            cur.execute("DELETE FROM chunks WHERE document_id = %s;", (doc_id,))
            if doc.chunks:
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, collection, rel_path, folder,
                        section, heading_path, chunk_index, char_len,
                        content, search_text, tsv, embedding
                    )
                    VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s,
                        setweight(to_tsvector(%s::regconfig, unaccent(%s)), 'A')
                        || setweight(to_tsvector(%s::regconfig, unaccent(%s)), 'B'),
                        %s
                    );
                    """,
                    [
                        (
                            ch.chunk_id,
                            doc_id,
                            collection,
                            doc.rel_path,
                            doc.folder,
                            ch.section,
                            ch.heading_path,
                            ch.chunk_index,
                            ch.char_len,
                            ch.content,
                            ch.search_text,
                            fts_config,
                            _split_identifiers(ch.header_text or ch.heading_path),
                            fts_config,
                            _split_identifiers(ch.content),
                            ch.embedding,
                        )
                        for ch in doc.chunks
                    ],
                )
                total_chunks += len(doc.chunks)

        cur.execute(
            "UPDATE collections SET updated_at = now() WHERE name = %s;",
            (collection,),
        )
    conn.commit()
    return total_chunks


def delete_documents(
    conn: psycopg.Connection,
    collection: str,
    rel_paths: list[str],
) -> int:
    """Delete documents by relative path (cascading to chunks)."""
    if not rel_paths:
        return 0
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM documents WHERE collection = %s AND rel_path = ANY(%s);",
            (collection, rel_paths),
        )
        deleted = cur.rowcount or 0
        cur.execute("UPDATE collections SET updated_at = now() WHERE name = %s;", (collection,))
    conn.commit()
    return deleted


def analyze_tables(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("ANALYZE documents;")
        cur.execute("ANALYZE chunks;")
    conn.commit()


def get_collection_stats(
    conn: psycopg.Connection,
    collection: str | None = None,
) -> list[dict[str, object]]:
    """Return live stats per collection stored in PostgreSQL."""
    sql = """
        SELECT
            c.name,
            c.fts_config,
            c.embed_model,
            c.embed_dim,
            c.updated_at,
            COUNT(DISTINCT d.id) AS doc_count,
            COALESCE(SUM(d.chunk_count), 0) AS chunk_count
        FROM collections c
        LEFT JOIN documents d ON d.collection = c.name
    """
    params: tuple[object, ...] = ()
    if collection:
        sql += " WHERE c.name = %s"
        params = (collection,)
    sql += " GROUP BY c.name ORDER BY c.name;"

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    conn.rollback()

    return [
        {
            "name": str(r[0]),
            "fts_config": str(r[1]),
            "embed_model": str(r[2]),
            "embed_dim": int(r[3]),
            "updated_at": r[4].isoformat() if r[4] is not None else None,
            "doc_count": int(r[5]),
            "chunk_count": int(r[6]),
        }
        for r in rows
    ]


def explain_query(
    conn: psycopg.Connection,
    sql: str,
    params: tuple[object, ...],
    setup_sql: list[str] | None = None,
) -> list[str]:
    """Run EXPLAIN (ANALYZE, BUFFERS) inside a rollback-safe transaction block."""
    try:
        with conn.cursor() as cur:
            for stmt in setup_sql or []:
                cur.execute(stmt)
            cur.execute(f"EXPLAIN (ANALYZE, BUFFERS) {sql}", params)
            return [str(row[0]) for row in cur.fetchall()]
    finally:
        conn.rollback()
