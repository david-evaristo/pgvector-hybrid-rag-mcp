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
