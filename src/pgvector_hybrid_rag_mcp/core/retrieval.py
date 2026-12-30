"""Filtered hybrid PostgreSQL + pgvector (HNSW) + RRF + Cross-Encoder retrieval."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import psycopg
from psycopg import sql as pg_sql
from pydantic import BaseModel

from pgvector_hybrid_rag_mcp.config import ALLOWED_FTS_CONFIGS
from pgvector_hybrid_rag_mcp.core.chunker import fold_accents
from pgvector_hybrid_rag_mcp.core.embeddings import LocalReranker
from pgvector_hybrid_rag_mcp.core.rrf import rrf_fuse
from pgvector_hybrid_rag_mcp.db.connection import supports_hnsw_iterative_scan
from pgvector_hybrid_rag_mcp.db.repository import explain_query


class SearchFilters(BaseModel):
    """Parameterized metadata filters applied across lexical, vector, and hybrid search."""

    collection: str | None = None
    collections: list[str] | None = None
    folder: str | None = None
    exclude_folders: list[str] | None = None
    tags: list[str] | None = None
    frontmatter: dict[str, Any] | None = None

    @property
    def resolved_collections(self) -> list[str]:
        if self.collections:
            cleaned: list[str] = []
            seen: set[str] = set()
            for raw in self.collections:
                name = raw.strip()
                if name and name not in seen:
                    seen.add(name)
                    cleaned.append(name)
            if cleaned:
                return cleaned
        if self.collection and self.collection.strip():
            return [self.collection.strip()]
        raise ValueError("At least one collection must be specified in SearchFilters")

    @property
    def is_multi_collection(self) -> bool:
        return len(self.resolved_collections) > 1

    @property
    def has_secondary_filters(self) -> bool:
        return bool(self.folder or self.exclude_folders or self.tags or self.frontmatter)


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    rel_path: str
    title: str
    folder: str
    section: str
    heading_path: str
    tags: list[str]
    score: float
    content: str
    collection: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    sql_ms: float
    rerank_ms: float = 0.0
    mode: str = "hybrid"

    @property
    def total_ms(self) -> float:
        return self.sql_ms + self.rerank_ms

    @property
    def chunk_ids(self) -> list[str]:
        return [h.chunk_id for h in self.hits]

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "sql_ms": round(self.sql_ms, 2),
            "rerank_ms": round(self.rerank_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "count": len(self.hits),
            "hits": [h.to_dict() for h in self.hits],
        }


def _build_filter_clause(filters: SearchFilters) -> tuple[str, list[object]]:
    target_collections = filters.resolved_collections
    clauses: list[str] = []
    params: list[object] = []

    if len(target_collections) == 1:
        clauses.append("c.collection = %s")
        params.append(target_collections[0])
    else:
        clauses.append("c.collection = ANY(%s::text[])")
        params.append(target_collections)

    if filters.folder:
        folder = filters.folder.strip().strip("/")
        if folder:
            clauses.append("(c.folder = %s OR starts_with(c.rel_path, %s))")
            params.extend([folder, f"{folder}/"])

    if filters.exclude_folders:
        clean_excludes = [
            cleaned
            for f in filters.exclude_folders
            if (cleaned := f.strip().strip("/"))
        ]
        for excl in clean_excludes:
            clauses.append("NOT (c.folder = %s OR starts_with(c.rel_path, %s))")
            params.extend([excl, f"{excl}/"])

    if filters.tags:
        clean_tags = [t.strip().lstrip("#").lower() for t in filters.tags if t.strip()]
        if clean_tags:
            clauses.append("d.tags && %s::text[]")
            params.append(clean_tags)

    if filters.frontmatter:
        clauses.append("d.frontmatter @> %s::jsonb")
        params.append(json.dumps(filters.frontmatter, ensure_ascii=False))

    return " AND ".join(clauses), params


def _row_to_hit(row: tuple[Any, ...]) -> SearchHit:
    return SearchHit(
        chunk_id=str(row[0]),
        rel_path=str(row[1]),
        title=str(row[2]),
        folder=str(row[3]),
        section=str(row[4]),
        heading_path=str(row[5]),
        tags=[str(t) for t in (row[6] or [])],
        score=float(row[7]),
        content=str(row[8]),
        collection=str(row[9]),
    )


def _get_collection_fts_config(conn: psycopg.Connection, collections: list[str]) -> str:
    if not collections:
        return "portuguese"
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT fts_config FROM collections WHERE name = ANY(%s::text[]);",
            (collections,),
        )
        rows = cur.fetchall()
    conn.rollback()
    configs = {str(r[0]) for r in rows if r and str(r[0]) in ALLOWED_FTS_CONFIGS}
    if len(configs) == 1:
        return next(iter(configs))
    return "portuguese"


def search_lexical(
    conn: psycopg.Connection,
    query: str,
    filters: SearchFilters,
    *,
    fts_config: str | None = None,
    limit: int = 30,
    trgm_floor: float = 0.12,
) -> SearchResult:
    """GIN-indexed FTS search with automatic pg_trgm fallback when FTS hits < limit."""
    cfg = fts_config or _get_collection_fts_config(conn, filters.resolved_collections)
    if cfg not in ALLOWED_FTS_CONFIGS:
        raise ValueError(f"Unsupported fts_config: {cfg!r}")
    folded_query = fold_accents(query)
    where_sql, filter_params = _build_filter_clause(filters)

    fts_sql = pg_sql.SQL(
        """
        WITH q AS (
            SELECT websearch_to_tsquery(%s::regconfig, unaccent(%s)) AS tsq
        )
        SELECT
            c.chunk_id, c.rel_path, d.title, c.folder, c.section, c.heading_path, d.tags,
            COALESCE(ts_rank_cd(c.tsv, q.tsq), 0.0) * 2.0 AS combined_score,
            c.content, c.collection
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN q
        WHERE {where} AND c.tsv @@ q.tsq
        ORDER BY combined_score DESC, c.chunk_id ASC
        LIMIT %s;
        """
    ).format(where=pg_sql.SQL(where_sql))
    fts_params = (cfg, query, *filter_params, limit)

    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(fts_sql, fts_params)
        rows = cur.fetchall()
        hits = [_row_to_hit(r) for r in rows]

        remaining = limit - len(hits)
        if remaining > 0:
            seen_ids = [h.chunk_id for h in hits]
            trgm_exclude = (
                pg_sql.SQL("AND NOT (c.chunk_id = ANY(%s::text[]))")
                if seen_ids
                else pg_sql.SQL("")
            )
            trgm_sql = pg_sql.SQL(
                """
                SELECT
                    c.chunk_id, c.rel_path, d.title, c.folder, c.section, c.heading_path, d.tags,
                    word_similarity(%s::text, c.search_text) AS combined_score,
                    c.content, c.collection
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE {where}
                  {exclude}
                  AND word_similarity(%s::text, c.search_text) >= %s
                ORDER BY combined_score DESC, c.chunk_id ASC
                LIMIT %s;
                """
            ).format(where=pg_sql.SQL(where_sql), exclude=trgm_exclude)
            trgm_params: list[object] = [folded_query, *filter_params]
            if seen_ids:
                trgm_params.append(seen_ids)
            trgm_params.extend([folded_query, trgm_floor, remaining])
            cur.execute(trgm_sql, tuple(trgm_params))
            hits.extend(_row_to_hit(r) for r in cur.fetchall())
    conn.rollback()
    sql_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult(hits=hits, sql_ms=sql_ms, mode="lexical")


def search_vector(
    conn: psycopg.Connection,
    query_embedding: list[float],
    filters: SearchFilters,
    *,
    limit: int = 30,
    ef_search: int = 40,
) -> SearchResult:
    where_sql, filter_params = _build_filter_clause(filters)
    use_iterative = (
        filters.has_secondary_filters or filters.is_multi_collection
    ) and supports_hnsw_iterative_scan(conn)

    sql = pg_sql.SQL(
        """
        SELECT
            c.chunk_id, c.rel_path, d.title, c.folder, c.section, c.heading_path, d.tags,
            1.0 - (c.embedding <=> %s::vector) AS cosine_sim,
            c.content, c.collection
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE {where}
        ORDER BY c.embedding <=> %s::vector ASC, c.chunk_id ASC
        LIMIT %s;
        """
    ).format(where=pg_sql.SQL(where_sql))
    params = (query_embedding, *filter_params, query_embedding, limit)

    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")
        if use_iterative:
            cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
        cur.execute(sql, params)
        rows = cur.fetchall()
    conn.rollback()
    sql_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult(hits=[_row_to_hit(r) for r in rows], sql_ms=sql_ms, mode="vector")


def search_hybrid_rrf(
    conn: psycopg.Connection,
    query: str,
    query_embedding: list[float],
    filters: SearchFilters,
    *,
    fts_config: str | None = None,
    candidate_limit: int = 30,
    rrf_k: int = 60,
    top_k: int = 5,
    ef_search: int = 40,
) -> SearchResult:
    lex = search_lexical(
        conn, query, filters, fts_config=fts_config, limit=candidate_limit
    )
    vec = search_vector(
        conn, query_embedding, filters, limit=candidate_limit, ef_search=ef_search
    )

    hit_map: dict[str, SearchHit] = {h.chunk_id: h for h in lex.hits}
    for hit in vec.hits:
        hit_map.setdefault(hit.chunk_id, hit)

    fused = rrf_fuse([lex.chunk_ids, vec.chunk_ids], k=rrf_k, top_n=top_k)
    hits = [
        SearchHit(
            chunk_id=hit_map[cid].chunk_id,
            rel_path=hit_map[cid].rel_path,
            title=hit_map[cid].title,
            folder=hit_map[cid].folder,
            section=hit_map[cid].section,
            heading_path=hit_map[cid].heading_path,
            tags=hit_map[cid].tags,
            score=score,
            content=hit_map[cid].content,
            collection=hit_map[cid].collection,
        )
        for cid, score in fused
    ]
    return SearchResult(hits=hits, sql_ms=lex.sql_ms + vec.sql_ms, mode="hybrid")


def search_hybrid_rerank(
    conn: psycopg.Connection,
    query: str,
    query_embedding: list[float],
    filters: SearchFilters,
    reranker: LocalReranker,
    *,
    fts_config: str | None = None,
    candidate_limit: int = 30,
    rrf_k: int = 60,
    pool_size: int = 20,
    top_k: int = 5,
    ef_search: int = 40,
) -> SearchResult:
    hybrid = search_hybrid_rrf(
        conn,
        query=query,
        query_embedding=query_embedding,
        filters=filters,
        fts_config=fts_config,
        candidate_limit=candidate_limit,
        rrf_k=rrf_k,
        top_k=pool_size,
        ef_search=ef_search,
    )
    hit_map = {h.chunk_id: h for h in hybrid.hits}
    docs = [(h.chunk_id, f"{h.heading_path}\n\n{h.content}") for h in hybrid.hits]

    t0 = time.perf_counter()
    reranked = reranker.rerank(query, docs, top_k=top_k)
    rerank_ms = (time.perf_counter() - t0) * 1000.0

    hits = [
        SearchHit(
            chunk_id=hit_map[cid].chunk_id,
            rel_path=hit_map[cid].rel_path,
            title=hit_map[cid].title,
            folder=hit_map[cid].folder,
            section=hit_map[cid].section,
            heading_path=hit_map[cid].heading_path,
            tags=hit_map[cid].tags,
            score=score,
            content=hit_map[cid].content,
            collection=hit_map[cid].collection,
        )
        for cid, score in reranked
    ]
    return SearchResult(
        hits=hits,
        sql_ms=hybrid.sql_ms,
        rerank_ms=rerank_ms,
        mode="hybrid_rerank",
    )


def explain_search(
    conn: psycopg.Connection,
    query: str,
    query_embedding: list[float] | None,
    filters: SearchFilters,
    *,
    mode: str = "vector",
    ef_search: int = 40,
    force_index: bool = False,
    top_k: int = 5,
) -> list[str]:
    """Run EXPLAIN (ANALYZE, BUFFERS) safely inside a rolled-back transaction."""
    where_sql, filter_params = _build_filter_clause(filters)
    setup_sql: list[str] = []

    if mode == "vector":
        if query_embedding is None:
            raise ValueError("query_embedding is required for vector explain")
        setup_sql.append(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")
        if force_index:
            setup_sql.append("SET LOCAL enable_seqscan = off;")
        sql = pg_sql.SQL(
            """
            SELECT c.chunk_id, 1.0 - (c.embedding <=> %s::vector) AS cosine_sim
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {where}
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s;
            """
        ).format(where=pg_sql.SQL(where_sql))
        params: tuple[object, ...] = (query_embedding, *filter_params, query_embedding, top_k)
        return explain_query(conn, sql.as_string(conn), params, setup_sql=setup_sql)

    cfg = _get_collection_fts_config(conn, filters.resolved_collections)
    folded_query = fold_accents(query)
    if force_index:
        setup_sql.append("SET LOCAL enable_seqscan = off;")
    sql = pg_sql.SQL(
        """
        WITH q AS (
            SELECT
                websearch_to_tsquery(%s::regconfig, unaccent(%s)) AS tsq,
                %s::text AS raw_q
        )
        SELECT c.chunk_id, COALESCE(ts_rank_cd(c.tsv, q.tsq), 0.0) AS fts_score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN q
        WHERE {where} AND (c.tsv @@ q.tsq OR word_similarity(q.raw_q, c.search_text) >= 0.12)
        ORDER BY fts_score DESC
        LIMIT %s;
        """
    ).format(where=pg_sql.SQL(where_sql))
    params = (cfg, query, folded_query, *filter_params, top_k)
    return explain_query(conn, sql.as_string(conn), params, setup_sql=setup_sql)
