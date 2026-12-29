"""MCP tool implementations for pgvector-hybrid-rag-mcp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pgvector_hybrid_rag_mcp.config import (
    Settings,
    load_collections,
    resolve_collection_name,
)
from pgvector_hybrid_rag_mcp.core.chunker import parse_frontmatter
from pgvector_hybrid_rag_mcp.core.embeddings import ModelRegistry
from pgvector_hybrid_rag_mcp.core.ingestor import sync_collection
from pgvector_hybrid_rag_mcp.core.retrieval import (
    SearchFilters,
    explain_search,
    search_hybrid_rerank,
    search_hybrid_rrf,
    search_lexical,
    search_vector,
)
from pgvector_hybrid_rag_mcp.db.connection import connect, get_pgvector_version
from pgvector_hybrid_rag_mcp.db.repository import get_collection_stats
from pgvector_hybrid_rag_mcp.db.schema import measure_index_sizes
from pgvector_hybrid_rag_mcp.security import resolve_within_root


@dataclass
class AppContext:
    """Shared runtime state holding settings and lazy-loaded ONNX model registry."""

    settings: Settings
    models: ModelRegistry

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> AppContext:
        resolved = settings or Settings()
        models = ModelRegistry(
            embed_model=resolved.embed_model,
            rerank_model=resolved.rerank_model,
            cache_dir=resolved.cache_dir,
        )
        return cls(settings=resolved, models=models)


def run_rag_search(
    ctx: AppContext,
    query: str,
    collection: str | None = None,
    mode: Literal["hybrid", "vector", "lexical"] = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    folder: str | None = None,
    exclude_folders: list[str] | None = None,
    tags: list[str] | None = None,
    frontmatter: dict[str, Any] | None = None,
    ef_search: int = 40,
) -> dict[str, object]:
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k < 1 or top_k > 50:
        raise ValueError("top_k must be between 1 and 50")
    if ef_search < 1 or ef_search > 1000:
        raise ValueError("ef_search must be between 1 and 1000")

    collections, default_name = load_collections(ctx.settings)
    col_name = resolve_collection_name(collection, collections, default_name)
    col_cfg = collections.get(col_name)
    fts_config = col_cfg.fts_config if col_cfg else None

    filters = SearchFilters(
        collection=col_name,
        folder=folder,
        exclude_folders=exclude_folders,
        tags=tags,
        frontmatter=frontmatter,
    )

    conn = connect(ctx.settings)
    try:
        if mode == "lexical":
            result = search_lexical(
                conn, query, filters, fts_config=fts_config, limit=top_k
            )
        elif mode == "vector":
            q_emb = ctx.models.get_embedder().embed_query(query)
            result = search_vector(
                conn, q_emb, filters, limit=top_k, ef_search=ef_search
            )
        elif rerank:
            q_emb = ctx.models.get_embedder().embed_query(query)
            reranker = ctx.models.get_reranker()
            result = search_hybrid_rerank(
                conn,
                query=query,
                query_embedding=q_emb,
                filters=filters,
                reranker=reranker,
                fts_config=fts_config,
                pool_size=max(20, top_k * 2),
                top_k=top_k,
                ef_search=ef_search,
            )
        else:
            q_emb = ctx.models.get_embedder().embed_query(query)
            result = search_hybrid_rrf(
                conn,
                query=query,
                query_embedding=q_emb,
                filters=filters,
                fts_config=fts_config,
                top_k=top_k,
                ef_search=ef_search,
            )
    finally:
        conn.close()

    payload = result.to_dict()
    payload["collection"] = col_name
    payload["reranked"] = bool(mode == "hybrid" and rerank)
    return payload


def run_rag_get_document(
    ctx: AppContext,
    rel_path: str,
    collection: str | None = None,
    max_chars: int = 12_000,
) -> dict[str, object]:
    if max_chars < 100 or max_chars > 100_000:
        raise ValueError("max_chars must be between 100 and 100000")

    collections, default_name = load_collections(ctx.settings)
    col_name = resolve_collection_name(collection, collections, default_name)
    col_cfg = collections.get(col_name)
    if col_cfg is None:
        raise ValueError(f"Collection {col_name!r} is not configured in collections.toml")

    target = resolve_within_root(col_cfg.path, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"Document not found in {col_name!r}: {rel_path}")

    raw = target.read_text(encoding="utf-8", errors="replace")
    frontmatter, body = parse_frontmatter(raw, source=rel_path)
    title = str(frontmatter.get("title") or target.stem)
    truncated = len(body) > max_chars
    return {
        "collection": col_name,
        "rel_path": rel_path,
        "title": title,
        "frontmatter": frontmatter,
        "total_chars": len(body),
        "truncated": truncated,
        "content": body[:max_chars],
    }


def run_rag_list_collections(ctx: AppContext) -> dict[str, object]:
    collections, default_name = load_collections(ctx.settings)
    db_stats: dict[str, dict[str, object]] = {}
    db_error: str | None = None
    try:
        conn = connect(ctx.settings)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.collections');")
                row = cur.fetchone()
                has_table = row is not None and row[0] is not None
            conn.rollback()
            if has_table:
                for stat in get_collection_stats(conn):
                    db_stats[str(stat["name"])] = stat
        finally:
            conn.close()
    except Exception as exc:
        db_error = f"{exc.__class__.__name__}: {exc}"

    all_names = sorted(set(collections) | set(db_stats))
    items: list[dict[str, object]] = []
    for name in all_names:
        cfg = collections.get(name)
        stat_row = db_stats.get(name)
        items.append(
            {
                "name": name,
                "is_default": name == default_name,
                "configured": cfg is not None,
                "fts_config": cfg.fts_config if cfg else (stat_row or {}).get("fts_config"),
                "indexed": stat_row is not None,
                "doc_count": (stat_row or {}).get("doc_count", 0),
                "chunk_count": (stat_row or {}).get("chunk_count", 0),
                "embed_model": (stat_row or {}).get("embed_model"),
                "embed_dim": (stat_row or {}).get("embed_dim"),
                "updated_at": (stat_row or {}).get("updated_at"),
            }
        )

    result: dict[str, object] = {
        "default_collection": default_name,
        "collections": items,
        "models_loaded": {
            "embedder": ctx.models.embedder_loaded,
            "reranker": ctx.models.reranker_loaded,
        },
    }
    if db_error:
        result["db_warning"] = db_error
    return result


def run_rag_status(ctx: AppContext, collection: str | None = None) -> dict[str, object]:
    conn = connect(ctx.settings)
    try:
        pgvector_ver = get_pgvector_version(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.collections');")
            row = cur.fetchone()
            has_table = row is not None and row[0] is not None
        conn.rollback()
        stats = get_collection_stats(conn, collection=collection) if has_table else []
        sizes = measure_index_sizes(conn) if has_table else {}
    finally:
        conn.close()

    return {
        "status": "ok",
        "host": ctx.settings.pghost,
        "port": ctx.settings.pgport,
        "database": ctx.settings.pgdatabase,
        "pgvector_version": pgvector_ver,
        "collections": stats,
        "relation_sizes": sizes,
        "models_loaded": {
            "embedder": ctx.models.embedder_loaded,
            "reranker": ctx.models.reranker_loaded,
        },
    }


def run_rag_ingest(
    ctx: AppContext,
    collection: str | None = None,
    dry_run: bool = False,
    rebuild: bool = False,
) -> dict[str, object]:
    collections, default_name = load_collections(ctx.settings)
    col_name = resolve_collection_name(collection, collections, default_name)
    col_cfg = collections.get(col_name)
    if col_cfg is None:
        available = ", ".join(sorted(collections)) or "none"
        raise ValueError(
            f"Collection {col_name!r} is not configured (fail-closed). "
            f"Configured collections: {available}"
        )

    conn = connect(ctx.settings)
    try:
        report = sync_collection(
            conn=conn,
            collection_cfg=col_cfg,
            embedder_factory=ctx.models.get_embedder,
            batch_size=ctx.settings.batch_size,
            dry_run=dry_run,
            rebuild=rebuild,
        )
    finally:
        conn.close()
    return report.to_dict()


def run_rag_explain(
    ctx: AppContext,
    query: str,
    collection: str | None = None,
    mode: Literal["vector", "lexical"] = "vector",
    ef_search: int = 40,
    force_index: bool = False,
    top_k: int = 5,
) -> dict[str, object]:
    if not query.strip():
        raise ValueError("query must not be empty")
    collections, default_name = load_collections(ctx.settings)
    col_name = resolve_collection_name(collection, collections, default_name)
    filters = SearchFilters(collection=col_name)

    q_emb = ctx.models.get_embedder().embed_query(query) if mode == "vector" else None
    conn = connect(ctx.settings)
    try:
        plan = explain_search(
            conn,
            query=query,
            query_embedding=q_emb,
            filters=filters,
            mode=mode,
            ef_search=ef_search,
            force_index=force_index,
            top_k=top_k,
        )
    finally:
        conn.close()
    return {
        "collection": col_name,
        "mode": mode,
        "ef_search": ef_search,
        "force_index": force_index,
        "plan": plan,
    }
