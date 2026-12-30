from pathlib import Path

import pytest

from pgvector_hybrid_rag_mcp.config import (
    CollectionConfig,
    Settings,
    resolve_collection_names,
)
from pgvector_hybrid_rag_mcp.core.retrieval import SearchFilters, SearchResult, _build_filter_clause
from pgvector_hybrid_rag_mcp.server import create_server
from pgvector_hybrid_rag_mcp.tools import (
    AppContext,
    run_rag_get_document,
    run_rag_ingest,
    run_rag_list_collections,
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


def test_resolve_collection_names_handles_all_and_list(tmp_path: Path):
    cols = {
        "beta": CollectionConfig(name="beta", path=tmp_path),
        "alpha": CollectionConfig(name="alpha", path=tmp_path),
    }
    assert resolve_collection_names("all", None, cols, "beta") == ["alpha", "beta"]
    assert resolve_collection_names("*", None, cols, "beta") == ["alpha", "beta"]
    assert resolve_collection_names(None, ["beta", "alpha", "beta"], cols, "beta") == [
        "beta",
        "alpha",
    ]
    assert resolve_collection_names(None, ["all"], cols, "beta") == ["alpha", "beta"]
    assert resolve_collection_names(None, None, cols, "beta") == ["beta"]


def test_rag_get_document_reads_python_and_json(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "mod.py").write_text("def sample():\n    return 42\n", encoding="utf-8")
    (vault / "cfg.json").write_text('{"ok": true}\n', encoding="utf-8")
    settings = Settings(collections_file=_write_cfg(tmp_path, vault))
    ctx = AppContext.from_settings(settings)

    py_doc = run_rag_get_document(ctx, rel_path="mod.py")
    assert py_doc["title"] == "mod"
    assert "def sample()" in str(py_doc["content"])

    json_doc = run_rag_get_document(ctx, rel_path="cfg.json")
    assert '"ok": true' in str(json_doc["content"])


def test_rag_ingest_all_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    v1 = tmp_path / "v1"
    v2 = tmp_path / "v2"
    v1.mkdir()
    v2.mkdir()
    (v1 / "a.md").write_text("# A", encoding="utf-8")
    (v2 / "b.md").write_text("# B", encoding="utf-8")
    cfg = tmp_path / "collections.toml"
    cfg.write_text(
        f'default_collection = "one"\n\n'
        f'[collections.one]\npath = "{v1.as_posix()}"\n\n'
        f'[collections.two]\npath = "{v2.as_posix()}"\n',
        encoding="utf-8",
    )
    settings = Settings(collections_file=cfg)
    ctx = AppContext.from_settings(settings)

    # Mock connect to avoid requiring live PostgreSQL in unit test
    class _DummyCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, *args):
            return None

        def fetchone(self):
            return (None,)

    class _DummyConn:
        def cursor(self):
            return _DummyCursor()

        def rollback(self):
            return None

        def close(self):
            return None

    import pgvector_hybrid_rag_mcp.tools as tools_mod

    monkeypatch.setattr(tools_mod, "connect", lambda _s: _DummyConn())
    report = run_rag_ingest(ctx, collection="all", dry_run=True)

    assert report["collection"] == "all"
    assert report["dry_run"] is True
    totals = report["totals"]
    assert isinstance(totals, dict)
    assert totals["added"] == 2
    assert len(report["collections"]) == 2  # type: ignore[arg-type]


def test_build_filter_clause_uses_starts_with_and_ignores_root_slash():
    filters = SearchFilters(
        collection="demo",
        folder="my_pkg/",
        exclude_folders=["/", "  ", "a_b/sub/"],
    )
    where_sql, params = _build_filter_clause(filters)
    assert "LIKE" not in where_sql
    assert "starts_with(c.rel_path, %s)" in where_sql
    assert "" not in params
    assert params == ["demo", "my_pkg", "my_pkg/", "a_b/sub", "a_b/sub/"]


def test_rag_search_subset_label_mixed_fts_and_list_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    v1 = tmp_path / "v1"
    v2 = tmp_path / "v2"
    v1.mkdir()
    v2.mkdir()
    cfg = tmp_path / "collections.toml"
    cfg.write_text(
        f'[collections.one]\n'
        f'path = "{v1.as_posix()}"\n'
        f'fts_config = "portuguese"\n'
        f'include_extensions = [".md", ".py"]\n\n'
        f'[collections.two]\n'
        f'path = "{v2.as_posix()}"\n'
        f'fts_config = "english"\n',
        encoding="utf-8",
    )
    settings = Settings(collections_file=cfg)
    ctx = AppContext.from_settings(settings)

    import pgvector_hybrid_rag_mcp.tools as tools_mod

    class _DummyCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, *args):
            return None

        def fetchone(self):
            return (None,)

    class _DummyConn:
        def cursor(self):
            return _DummyCursor()

        def rollback(self):
            return None

        def close(self):
            return None

    captured: dict[str, object] = {}

    def fake_lexical(_conn, _q, _filters, *, fts_config=None, limit=5):
        captured["fts_config"] = fts_config
        return SearchResult(mode="lexical", hits=[], sql_ms=1.0, rerank_ms=0.0)

    monkeypatch.setattr(tools_mod, "connect", lambda _s: _DummyConn())
    monkeypatch.setattr(tools_mod, "search_lexical", fake_lexical)

    res_subset = run_rag_search(ctx, query="abc", collections=["one", "two"], mode="lexical")
    assert res_subset["collection"] == "one,two"
    assert res_subset["collections"] == ["one", "two"]
    assert captured["fts_config"] == "portuguese"

    res_all = run_rag_search(ctx, query="abc", collection="all", mode="lexical")
    assert res_all["collection"] == "all"

    listed = run_rag_list_collections(ctx)
    items = {item["name"]: item for item in listed["collections"]}  # type: ignore[union-attr]
    assert items["one"]["include_extensions"] == [".md", ".py"]
    assert items["two"]["include_extensions"] == [".md"]
