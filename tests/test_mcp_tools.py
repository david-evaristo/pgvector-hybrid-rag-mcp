from pathlib import Path

import pytest

from pgvector_hybrid_rag_mcp.config import Settings
from pgvector_hybrid_rag_mcp.server import create_server
from pgvector_hybrid_rag_mcp.tools import (
    AppContext,
    run_rag_get_document,
    run_rag_ingest,
    run_rag_search,
)


def _write_cfg(tmp_path: Path, vault_dir: Path) -> Path:
    cfg = tmp_path / "collections.toml"
    cfg.write_text(
        f'default_collection = "demo"\n\n'
        f"[collections.demo]\n"
        f'path = "{vault_dir.as_posix()}"\n'
        f'fts_config = "portuguese"\n',
        encoding="utf-8",
    )
    return cfg


def test_server_registers_expected_six_tools_without_loading_models(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    settings = Settings(collections_file=_write_cfg(tmp_path, vault))
    ctx = AppContext.from_settings(settings)
    server = create_server(ctx)

    assert server is not None
    assert server.name == "pgvector-hybrid-rag-mcp"
    assert server.website_url == "https://github.com/david-evaristo/pgvector-hybrid-rag-mcp"
    assert server.icons is not None and len(server.icons) == 1
    assert server.icons[0].sizes == ["96x96"]
    assert server.instructions is not None
    for tool_name in (
        "rag_list_collections",
        "rag_status",
        "rag_search",
        "rag_get_document",
        "rag_ingest",
        "rag_explain",
    ):
        assert tool_name in server.instructions
    assert ctx.models.embedder_loaded is False
    assert ctx.models.reranker_loaded is False


async def test_fastmcp_list_tools_exposes_six_tools(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    settings = Settings(collections_file=_write_cfg(tmp_path, vault))
    server = create_server(AppContext.from_settings(settings))

    tools = await server.list_tools()
    names = {t.name for t in tools}
    assert names == {
        "rag_search",
        "rag_get_document",
        "rag_list_collections",
        "rag_status",
        "rag_ingest",
        "rag_explain",
    }
    for tool in tools:
        ann = tool.annotations
        assert ann is not None, f"Tool {tool.name} missing annotations"
        dumped = ann.model_dump(by_alias=True, exclude_none=True)
        for field in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
            assert field in dumped, f"Tool {tool.name} missing serialized hint {field}"
            assert isinstance(dumped[field], bool), (
                f"Tool {tool.name}.{field} must be bool, got {dumped[field]!r}"
            )
        assert dumped["destructiveHint"] is False
        assert dumped["idempotentHint"] is True
        assert dumped["openWorldHint"] is False
        expected_ro = tool.name != "rag_ingest"
        assert dumped["readOnlyHint"] is expected_ro


def test_rag_ingest_rejects_unconfigured_collection(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    settings = Settings(collections_file=_write_cfg(tmp_path, vault))
    ctx = AppContext.from_settings(settings)

    with pytest.raises(ValueError, match="fail-closed"):
        run_rag_ingest(ctx, collection="arbitrary-unconfigured")


def test_rag_get_document_reads_and_blocks_traversal(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("---\ntitle: Teste\n---\n# Hello\nWorld!", encoding="utf-8")
    settings = Settings(collections_file=_write_cfg(tmp_path, vault))
    ctx = AppContext.from_settings(settings)

    doc = run_rag_get_document(ctx, rel_path="note.md", max_chars=200)
    assert doc["title"] == "Teste"
    assert doc["truncated"] is False
    assert "World!" in str(doc["content"])

    with pytest.raises(ValueError, match="escapes"):
        run_rag_get_document(ctx, rel_path="../outside.md")
    with pytest.raises(ValueError, match="sensitive"):
        run_rag_get_document(ctx, rel_path="../secret.md")


def test_rag_search_validates_inputs(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    settings = Settings(collections_file=_write_cfg(tmp_path, vault))
    ctx = AppContext.from_settings(settings)

    with pytest.raises(ValueError, match="empty"):
        run_rag_search(ctx, query="   ")
    with pytest.raises(ValueError, match="top_k"):
        run_rag_search(ctx, query="teste", top_k=100)
