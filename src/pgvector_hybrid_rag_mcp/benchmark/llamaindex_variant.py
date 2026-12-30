"""Optional Stage 5 comparative pipeline using LlamaIndex PGVectorStore (hybrid_search=True)."""

from __future__ import annotations

import re
import time
from typing import Any

import psycopg
from psycopg import sql as pg_sql

from pgvector_hybrid_rag_mcp.config import Settings
from pgvector_hybrid_rag_mcp.core.chunker import Chunk
from pgvector_hybrid_rag_mcp.core.embeddings import LocalEmbedder, LocalReranker
from pgvector_hybrid_rag_mcp.core.retrieval import SearchHit, SearchResult


def _import_llama_index() -> tuple[Any, ...]:
    try:
        from llama_index.core import QueryBundle, StorageContext, VectorStoreIndex
        from llama_index.core.embeddings import BaseEmbedding
        from llama_index.core.postprocessor.types import BaseNodePostprocessor
        from llama_index.core.schema import NodeWithScore, TextNode
        from llama_index.core.vector_stores.types import VectorStoreQueryMode
        from llama_index.vector_stores.postgres import PGVectorStore
        from pydantic import PrivateAttr
    except ImportError as exc:
        raise RuntimeError(
            "Optional benchmark dependencies not installed. "
            "Run: uv sync --extra benchmark"
        ) from exc
    return (
        QueryBundle,
        StorageContext,
        VectorStoreIndex,
        BaseEmbedding,
        BaseNodePostprocessor,
        NodeWithScore,
        TextNode,
        VectorStoreQueryMode,
        PGVectorStore,
        PrivateAttr,
    )


class LlamaIndexHybridPipeline:
    """Isolated PGVectorStore hybrid retrieval + cross-encoder postprocessor."""

    def __init__(
        self,
        settings: Settings,
        embedder: LocalEmbedder,
        reranker: LocalReranker,
        table_name: str = "llamaindex_chunks",
        embed_dim: int = 384,
    ) -> None:
        (
            self._QueryBundle,
            self._StorageContext,
            self._VectorStoreIndex,
            BaseEmbedding,
            BaseNodePostprocessor,
            NodeWithScore,
            self._TextNode,
            self._VectorStoreQueryMode,
            self._PGVectorStore,
            PrivateAttr,
        ) = _import_llama_index()

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name):
            raise ValueError(f"Invalid table_name identifier: {table_name!r}")
        self.settings = settings
        self.table_name = table_name
        self.embed_dim = embed_dim
        self.ingest_ms: float = 0.0
        self.row_count: int = 0
        self._retriever: Any = None

        class _FastEmbedAdapter(BaseEmbedding):  # type: ignore[valid-type, misc]
            _embedder: LocalEmbedder = PrivateAttr()

            def __init__(self, inner: LocalEmbedder, **kwargs: Any) -> None:
                super().__init__(model_name=inner.model_name, **kwargs)
                self._embedder = inner

            def _get_query_embedding(self, query: str) -> list[float]:
                return self._embedder.embed_query(query)

            async def _aget_query_embedding(self, query: str) -> list[float]:
                return self._embedder.embed_query(query)

            def _get_text_embedding(self, text: str) -> list[float]:
                return self._embedder.embed_texts([text])[0]

            def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
                return self._embedder.embed_texts(texts)

        class _CrossEncoderPostprocessor(BaseNodePostprocessor):  # type: ignore[valid-type, misc]
            top_n: int = 5
            _reranker: LocalReranker = PrivateAttr()

            def __init__(self, inner: LocalReranker, top_n: int = 5, **kwargs: Any) -> None:
                super().__init__(top_n=top_n, **kwargs)
                self._reranker = inner

            def _postprocess_nodes(
                self,
                nodes: list[Any],
                query_bundle: Any | None = None,
            ) -> list[Any]:
                if not nodes or query_bundle is None:
                    return nodes[: self.top_n]
                node_by_id = {n.node.metadata["chunk_id"]: n for n in nodes}
                docs = [(n.node.metadata["chunk_id"], n.node.get_content()) for n in nodes]
                reranked = self._reranker.rerank(query_bundle.query_str, docs, top_k=self.top_n)
                return [
                    NodeWithScore(node=node_by_id[cid].node, score=score)
                    for cid, score in reranked
                ]

        self._embed_adapter = _FastEmbedAdapter(embedder)
        self._postprocessor = _CrossEncoderPostprocessor(reranker, top_n=5)

    def _reset_table(self) -> None:
        full_table = pg_sql.Identifier("public", f"data_{self.table_name}")
        with psycopg.connect(self.settings.dsn(), autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(pg_sql.SQL("DROP TABLE IF EXISTS {};").format(full_table))

    def build(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self._reset_table()
        t0 = time.perf_counter()
        vector_store = self._PGVectorStore.from_params(
            host=self.settings.pghost,
            port=str(self.settings.pgport),
            database=self.settings.pgdatabase,
            user=self.settings.pguser,
            password=self.settings.pgpassword,
            table_name=self.table_name,
            schema_name="public",
            hybrid_search=True,
            text_search_config="english",
            embed_dim=self.embed_dim,
            hnsw_kwargs={
                "hnsw_m": 16,
                "hnsw_ef_construction": 64,
                "hnsw_ef_search": 40,
                "hnsw_dist_method": "vector_cosine_ops",
            },
        )
        nodes = [
            self._TextNode(
                id_=ch.chunk_id,
                text=f"{ch.section}\n\n{ch.content}",
                metadata={
                    "chunk_id": ch.chunk_id,
                    "section": ch.section,
                    "heading_path": ch.heading_path,
                    "rel_path": ch.source,
                },
                embedding=emb,
            )
            for ch, emb in zip(chunks, embeddings, strict=True)
        ]
        storage_ctx = self._StorageContext.from_defaults(vector_store=vector_store)
        index = self._VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_ctx,
            embed_model=self._embed_adapter,
            show_progress=False,
        )
        self._retriever = index.as_retriever(
            vector_store_query_mode=self._VectorStoreQueryMode.HYBRID,
            similarity_top_k=10,
            sparse_top_k=10,
        )
        self.ingest_ms = (time.perf_counter() - t0) * 1000.0

        full_table = pg_sql.Identifier("public", f"data_{self.table_name}")
        with psycopg.connect(self.settings.dsn(), autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(pg_sql.SQL("SELECT COUNT(*) FROM {};").format(full_table))
            row = cur.fetchone()
            self.row_count = int(row[0]) if row else 0

    def search(self, query: str) -> SearchResult:
        if self._retriever is None:
            raise RuntimeError("Call build() before search().")

        t0 = time.perf_counter()
        nodes = self._retriever.retrieve(query)
        sql_ms = (time.perf_counter() - t0) * 1000.0

        seen: set[str] = set()
        unique_nodes: list[Any] = []
        for node in nodes:
            cid = node.node.metadata["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            unique_nodes.append(node)

        t1 = time.perf_counter()
        reranked = self._postprocessor.postprocess_nodes(
            unique_nodes,
            query_bundle=self._QueryBundle(query_str=query),
        )
        rerank_ms = (time.perf_counter() - t1) * 1000.0

        hits = [
            SearchHit(
                chunk_id=str(n.node.metadata["chunk_id"]),
                rel_path=str(n.node.metadata["rel_path"]),
                title=str(n.node.metadata["rel_path"]),
                folder="",
                section=str(n.node.metadata["section"]),
                heading_path=str(n.node.metadata["heading_path"]),
                tags=[],
                score=float(n.score or 0.0),
                content=str(n.node.get_content()),
                collection="llamaindex",
            )
            for n in reranked
        ]
        return SearchResult(hits=hits, sql_ms=sql_ms, rerank_ms=rerank_ms, mode="llamaindex")
