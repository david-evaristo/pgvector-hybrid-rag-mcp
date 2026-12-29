from pathlib import Path

import pytest

from pgvector_hybrid_rag_mcp.security import (
    is_sensitive_path,
    resolve_within_root,
    should_exclude,
)


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "config/.env.production",
        "certs/server.pem",
        "keys/private.key",
        "ssh/id_rsa",
        ".ssh/config.md",
        "notes/api_secret.md",
        "notes/db_credentials.md",
    ],
)
def test_sensitive_paths_blocked(path: str):
    assert is_sensitive_path(path) is True


@pytest.mark.parametrize(
    "path",
    [
        "01-Projects/architecture.md",
        "Daily/2026-12-29.md",
        "03-Resources/postgresql-fts.md",
    ],
)
def test_normal_notes_allowed(path: str):
    assert is_sensitive_path(path) is False


def test_resolve_within_root_blocks_traversal_and_symlink_escape(tmp_path: Path):
    root = tmp_path / "vault"
    root.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("external")
    inside = root / "ok.md"
    inside.write_text("hello")
    escape_link = root / "escape.md"
    escape_link.symlink_to(outside)

    assert resolve_within_root(root, "ok.md") == inside.resolve()

    with pytest.raises(ValueError, match="escapes"):
        resolve_within_root(root, "../outside.md")
    with pytest.raises(ValueError, match="Absolute"):
        resolve_within_root(root, "/etc/passwd")
    with pytest.raises(ValueError, match="escapes"):
        resolve_within_root(root, "escape.md")
    with pytest.raises(ValueError, match="sensitive"):
        resolve_within_root(root, ".env")


def test_should_exclude_recursive_directory_globs():
    globs = [".obsidian/**", ".trash/**", ".git/**", "07-Exports/**"]
    assert should_exclude(".obsidian/plugins/foo/data.md", globs) is True
    assert should_exclude("07-Exports/sub/report.md", globs) is True
    assert should_exclude(".trash/old.md", globs) is True
    assert should_exclude("06-Sessions/session-1.md", globs) is False
    assert should_exclude("01-Projects/app/readme.md", globs) is False


def test_should_exclude_nested_double_star_segments():
    globs = ["arquivados/**", "**/.venv/**", "**/node_modules/**"]
    assert should_exclude("arquivados/legacy/README.md", globs) is True
    assert should_exclude(".venv/__probe__", globs) is True
    assert should_exclude("apps/ai-agents/.venv/__probe__", globs) is True
    assert should_exclude("apps/web/node_modules/pkg/README.md", globs) is True
    assert should_exclude("apps/ai-agents/README.md", globs) is False
