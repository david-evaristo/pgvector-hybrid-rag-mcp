"""PostgreSQL connection helper with extension bootstrap and pgvector registration."""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from pgvector_hybrid_rag_mcp.config import Settings

_iterative_scan_cache: dict[str, bool] = {}
_extensions_ready_cache: set[str] = set()
_REQUIRED_EXTENSIONS: tuple[str, ...] = ("vector", "pg_trgm", "unaccent")


def connect(settings: Settings) -> psycopg.Connection:
    """Open a psycopg3 connection, ensure required extensions exist, and register vector type."""
    conn = psycopg.connect(
        settings.dsn(),
        autocommit=False,
        connect_timeout=settings.pgconnect_timeout,
    )
    key = f"{conn.info.host}:{conn.info.port}/{conn.info.dbname}"
    if key not in _extensions_ready_cache:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT extname FROM pg_extension WHERE extname = ANY(%s::text[]);",
                (list(_REQUIRED_EXTENSIONS),),
            )
            installed = {str(row[0]) for row in cur.fetchall()}
            missing = [ext for ext in _REQUIRED_EXTENSIONS if ext not in installed]
            for ext in missing:
                cur.execute(f"CREATE EXTENSION IF NOT EXISTS {ext};")
        if missing:
            conn.commit()
        else:
            conn.rollback()
        _extensions_ready_cache.add(key)
    register_vector(conn)
    return conn


def get_pgvector_version(conn: psycopg.Connection) -> str:
    with conn.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
        row = cur.fetchone()
    conn.rollback()
    return str(row[0]) if row else "unknown"


def _parse_version(version_str: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in version_str.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def supports_hnsw_iterative_scan(conn: psycopg.Connection) -> bool:
    """Return True if installed pgvector version is >= 0.8.0 (supports hnsw.iterative_scan)."""
    key = f"{conn.info.host}:{conn.info.port}/{conn.info.dbname}"
    if key in _iterative_scan_cache:
        return _iterative_scan_cache[key]
    version = get_pgvector_version(conn)
    supported = _parse_version(version) >= (0, 8, 0)
    _iterative_scan_cache[key] = supported
    return supported
