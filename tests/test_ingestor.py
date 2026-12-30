import hashlib
from pathlib import Path

from pgvector_hybrid_rag_mcp.config import CollectionConfig
from pgvector_hybrid_rag_mcp.core.ingestor import plan_sync


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_plan_sync_classifies_add_update_unchanged_delete_and_guards(tmp_path: Path):
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / "07-Exports").mkdir(parents=True)
    (vault / "notes").mkdir(parents=True)

    (vault / "notes" / "new.md").write_text("# New", encoding="utf-8")
    (vault / "notes" / "same.md").write_text("# Same", encoding="utf-8")
    (vault / "notes" / "changed.md").write_text("# Changed v2", encoding="utf-8")
    (vault / "notes" / "api_secret.md").write_text("# Secret", encoding="utf-8")
    (vault / "notes" / "huge.md").write_text("x" * 2048, encoding="utf-8")
    (vault / ".obsidian" / "ignored.md").write_text("# Hidden", encoding="utf-8")
    (vault / "07-Exports" / "export.md").write_text("# Export", encoding="utf-8")

    existing = {
        "notes/same.md": _sha("# Same"),
        "notes/changed.md": _sha("# Changed v1"),
        "notes/deleted.md": _sha("# Gone"),
    }
    cfg = CollectionConfig(
        name="demo",
        path=vault,
        fts_config="portuguese",
        exclude_globs=[".obsidian/**", "07-Exports/**"],
        max_file_bytes=1024,
    )

    plan = plan_sync(cfg, existing)
    assert [c.rel_path for c in plan.to_add] == ["notes/new.md"]
    assert [c.rel_path for c in plan.to_update] == ["notes/changed.md"]
    assert plan.unchanged == ["notes/same.md"]
    assert plan.to_delete == ["notes/deleted.md"]
    assert plan.skipped_oversized == 1
    assert plan.skipped_sensitive == 1
    assert plan.skipped_excluded == 2


def test_plan_sync_respects_include_extensions_and_blocks_secrets(tmp_path: Path):
    vault = tmp_path / "multi"
    vault.mkdir()
    (vault / "readme.md").write_text("# Readme", encoding="utf-8")
    (vault / "app.py").write_text("def run(): pass", encoding="utf-8")
    (vault / "config.toml").write_text("a = 1", encoding="utf-8")
    (vault / "secret_config.json").write_text('{"k": "v"}', encoding="utf-8")
    (vault / "ignored.bin").write_bytes(b"xxx")
    (vault / "private.pem").write_text("KEY", encoding="utf-8")
    (vault / ".env").write_text("FOO=bar", encoding="utf-8")

    cfg = CollectionConfig(
        name="multi",
        path=vault,
        fts_config="portuguese",
        include_extensions=["md", ".PY", ".toml", ".json", ".pem"],
        exclude_globs=[],
        max_file_bytes=4096,
    )
    assert cfg.include_extensions == [".md", ".py", ".toml", ".json", ".pem"]

    plan = plan_sync(cfg, {})
    assert [c.rel_path for c in plan.to_add] == ["app.py", "config.toml", "readme.md"]
    assert plan.skipped_sensitive == 2  # private.pem + secret_config.json (.env not in exts)


def test_plan_sync_skips_binary_and_unsupported_and_deletes_turned_binary(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "good.txt").write_text("plain text", encoding="utf-8")
    (vault / "binary_new.txt").write_bytes(b"hello\x00world")
    (vault / "turned_binary.txt").write_bytes(b"now\x00binary")
    (vault / "image.png").write_bytes(b"\x89PNG\r\n")

    existing = {
        "turned_binary.txt": _sha("was text before"),
    }
    cfg = CollectionConfig(
        name="demo",
        path=vault,
        fts_config="portuguese",
        include_extensions=[".txt", ".png"],
        exclude_globs=[],
        max_file_bytes=4096,
    )

    plan = plan_sync(cfg, existing)
    assert [c.rel_path for c in plan.to_add] == ["good.txt"]
    assert plan.to_update == []
    assert plan.to_delete == ["turned_binary.txt"]

