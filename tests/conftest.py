"""Shared pytest fixtures isolating unit tests from live user env files."""

from __future__ import annotations

import pytest

from pgvector_hybrid_rag_mcp.config import Settings
from pgvector_hybrid_rag_mcp.db import connection


@pytest.fixture(autouse=True)
def _isolate_settings_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from accidentally reading ~/.config/pgvector-hybrid-rag-mcp/.env or .env."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    connection._extensions_ready_cache.clear()
    connection._iterative_scan_cache.clear()
