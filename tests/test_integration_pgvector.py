import math
import os
from pathlib import Path

import pytest

from pgvector_hybrid_rag_mcp.config import CollectionConfig, Settings
from pgvector_hybrid_rag_mcp.core.ingestor import sync_collection
from pgvector_hybrid_rag_mcp.core.retrieval import (
    SearchFilters,
    explain_search,
    search_hybrid_rrf,
    search_lexical,
)
from pgvector_hybrid_rag_mcp.db.connection import connect
from pgvector_hybrid_rag_mcp.db.schema import upsert_collection_meta


class _FakeEmbedder:
    """Deterministic 4-dim unit-vector embedder for fast DB integration tests."""

    model_name = "fake-4d"

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)

    @staticmethod
    def _vec(text: str) -> list[float]:
        low = text.lower()
        raw = [
            1.0 if "postgres" in low or "banco" in low else 0.1,
            1.0 if "configura" in low or "hnsw" in low else 0.1,
            1.0 if "mcp" in low or "agente" in low else 0.1,
            1.0 if "backup" in low or "rclone" in low else 0.1,
        ]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]


@pytest.mark.integration
def test_incremental_sync_filters_accent_folding_and_explain(tmp_path: Path):
    settings = Settings(pgport=int(os.environ.get("RAG_PGPORT", "5433")))
    vault = tmp_path / "vault"
    (vault / "01-Projects").mkdir(parents=True)
    (vault / "06-Sessions").mkdir(parents=True)

    doc_a = vault / "01-Projects" / "pg-setup.md"
    doc_a.write_text(
        "---\ntitle: Configuração PostgreSQL\ntags: [postgres, rag]\n---\n"
        "# Banco\nConfiguração de índice HNSW no PostgreSQL.\n",
        encoding="utf-8",
    )
    doc_b = vault / "06-Sessions" / "chat-backup.md"
    doc_b.write_text(
        "---\ntitle: Sessão Backup\ntags: [backup]\n---\n"
        "# Rotina\nEstratégia de backup diário com rclone.\n",
        encoding="utf-8",
    )

    cfg = CollectionConfig(
        name="itest_vault",
        path=vault,
        fts_config="portuguese",
        exclude_globs=[".obsidian/**", "07-Exports/**"],
    )
    embedder = _FakeEmbedder()

    conn = connect(settings)
    try:
        # 1. Dry run reports planned additions without mutating state
        dry = sync_collection(conn, cfg, lambda: embedder, dry_run=True)
        assert dry.dry_run is True
        assert dry.added == 2

        # 2. First real sync adds both docs
        first = sync_collection(conn, cfg, lambda: embedder, rebuild=True)
        assert first.added == 2
        assert first.chunks_written == 2

        # 3. Second sync is idempotent no-op
        second = sync_collection(conn, cfg, lambda: embedder)
        assert second.added == 0
        assert second.updated == 0
        assert second.unchanged == 2
        assert second.deleted == 0

        # 4. Accent-insensitive PT-BR lexical search ("configuracao" matches "Configuração")
        lex = search_lexical(
            conn,
            "configuracao indice",
            SearchFilters(collection="itest_vault", tags=["postgres"]),
            fts_config="portuguese",
        )
        assert len(lex.hits) == 1
        assert lex.hits[0].rel_path == "01-Projects/pg-setup.md"

        # 5. Hybrid RRF with exclude_folders hides 06-Sessions
        hybrid = search_hybrid_rrf(
            conn,
            query="backup rclone",
            query_embedding=embedder.embed_query("backup rclone"),
            filters=SearchFilters(collection="itest_vault", exclude_folders=["06-Sessions"]),
            fts_config="portuguese",
            top_k=5,
        )
        assert all(h.folder != "06-Sessions" for h in hybrid.hits)

        # 6. EXPLAIN (ANALYZE, BUFFERS) works safely and rolls back
        plan = explain_search(
            conn,
            query="configuração hnsw",
            query_embedding=embedder.embed_query("configuração hnsw"),
            filters=SearchFilters(collection="itest_vault"),
            mode="vector",
            ef_search=40,
            force_index=True,
        )
        assert any("Execution Time" in line for line in plan)

        # 7. Model mismatch raises ValueError unless rebuild=True
        with pytest.raises(ValueError, match="mismatch"):
            upsert_collection_meta(
                conn,
                name="itest_vault",
                fts_config="portuguese",
                embed_model="different-model",
                embed_dim=4,
                rebuild=False,
            )

        # 8. Multi-collection search, setweight A/B ranking, split identifiers, nested exclude
        code_dir = tmp_path / "code_col"
        code_dir.mkdir(parents=True)
        (code_dir / "helper.py").write_text(
            "def resolveWithinRoot(credit_card_account_id):\n"
            "    return credit_card_account_id\n",
            encoding="utf-8",
        )
        cfg_code = CollectionConfig(
            name="itest_code",
            path=code_dir,
            fts_config="portuguese",
            include_extensions=[".py"],
            exclude_globs=[],
        )
        code_sync = sync_collection(conn, cfg_code, lambda: embedder, rebuild=True)
        assert code_sync.added == 1

        # Split identifier matches directly via FTS GIN
        id_lex = search_lexical(
            conn,
            "credit card account",
            SearchFilters(collection="itest_code"),
            fts_config="portuguese",
        )
        assert len(id_lex.hits) == 1
        assert id_lex.hits[0].collection == "itest_code"

        camel_lex = search_lexical(
            conn,
            "resolve within root",
            SearchFilters(collection="itest_code"),
            fts_config="portuguese",
        )
        assert len(camel_lex.hits) == 1
        assert camel_lex.hits[0].rel_path == "helper.py"

        # Multi-collection search returns hits from both collections
        multi = search_hybrid_rrf(
            conn,
            query="configuração resolve",
            query_embedding=embedder.embed_query("configuração"),
            filters=SearchFilters(collections=["itest_vault", "itest_code"]),
            fts_config="portuguese",
            top_k=5,
        )
        assert {h.collection for h in multi.hits} == {"itest_vault", "itest_code"}

        # setweight A/B: title/heading match outranks body-only match
        sub_dir = vault / "01-Projects" / "sub"
        sub_dir.mkdir(parents=True)
        (vault / "01-Projects" / "title-hit.md").write_text(
            "---\ntitle: Orquestração Zeta\n---\n# Orquestração Zeta\nTexto simples.\n",
            encoding="utf-8",
        )
        (sub_dir / "body-hit.md").write_text(
            "---\ntitle: Outro Assunto\n---\n# Outro\nMenciona zeta apenas no corpo.\n",
            encoding="utf-8",
        )
        sync_collection(conn, cfg, lambda: embedder)
        weighted = search_lexical(
            conn,
            "zeta",
            SearchFilters(collection="itest_vault"),
            fts_config="portuguese",
        )
        assert weighted.hits[0].rel_path == "01-Projects/title-hit.md"

        # Nested exclude_folders removes 01-Projects/sub/*
        nested_excl = search_lexical(
            conn,
            "zeta",
            SearchFilters(collection="itest_vault", exclude_folders=["01-Projects/sub"]),
            fts_config="portuguese",
        )
        assert all("01-Projects/sub" not in h.rel_path for h in nested_excl.hits)

        # 9. Update + Delete cascade
        doc_a.write_text(
            "---\ntitle: Configuração PostgreSQL\ntags: [postgres, mcp]\n---\n"
            "# Banco\nAgente MCP consultando PostgreSQL HNSW.\n",
            encoding="utf-8",
        )
        doc_b.unlink()
        third = sync_collection(conn, cfg, lambda: embedder)
        assert third.updated == 1
        assert third.deleted == 1

        # Clean up test tables so subsequent benchmark runs can pick any vector dimension
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS chunks, documents, collections;")
        conn.commit()
    finally:
        conn.close()
