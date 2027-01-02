"""Offline unit tests for cloud PostgreSQL support (DSN, TLS, extension cache, guards)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pgvector_hybrid_rag_mcp.config import Settings
from pgvector_hybrid_rag_mcp.db import connection, container
from pgvector_hybrid_rag_mcp.tools import AppContext, run_rag_status


def test_settings_dsn_and_tls_validation() -> None:
    local = Settings()
    assert local.is_remote() is False
    assert "host=127.0.0.1" in local.dsn()
    assert "sslmode=" not in local.dsn()

    local_tls = Settings(
        pgsslmode="VERIFY-FULL",
        pgchannel_binding="Require",
        pgsslrootcert="system",
    )
    assert local_tls.pgsslmode == "verify-full"
    assert local_tls.pgchannel_binding == "require"
    dsn = local_tls.dsn()
    assert "sslmode=verify-full" in dsn
    assert "channel_binding=require" in dsn
    assert "sslrootcert=system" in dsn

    with pytest.raises(ValueError, match="Unsupported pgsslmode"):
        Settings(pgsslmode="bogus")
    with pytest.raises(ValueError, match="Unsupported pgchannel_binding"):
        Settings(pgchannel_binding="invalid")


def test_settings_pgdsn_precedence_and_tls_injection() -> None:
    s = Settings(
        pgdsn="postgresql://user:pass@ep-demo.sa-east-1.aws.neon.tech/rag_mcp?sslmode=require",
        pgsslmode="verify-full",
        pgchannel_binding="require",
        pgsslrootcert="system",
    )
    assert s.is_remote() is True
    dsn = s.dsn()
    assert dsn.startswith("postgresql://user:pass@ep-demo.sa-east-1.aws.neon.tech/rag_mcp?")
    # Existing sslmode in URI is preserved; missing params are appended
    assert "sslmode=require" in dsn
    assert "channel_binding=require" in dsn
    assert "sslrootcert=system" in dsn

    kv = Settings(
        pgdsn="host=ep-demo.sa-east-1.aws.neon.tech port=5432 dbname=rag_mcp user=u password=p",
        pgsslmode="verify-full",
    )
    assert kv.is_remote() is True
    assert "sslmode=verify-full" in kv.dsn()

    loopback_uri = Settings(pgdsn="postgresql://rag:pw@localhost:5434/rag_mcp")
    assert loopback_uri.is_remote() is False
    assert Settings(pgdsn="   ").pgdsn is None
    assert Settings(pghost="db.example.com").is_remote() is True


def test_settings_loads_explicit_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "cloud.env"
    env_file.write_text(
        'RAG_PGDSN="postgresql://u:secret@ep-x.aws.neon.tech/db?sslmode=verify-full"\n'
        "RAG_PGCONNECT_TIMEOUT=25\n",
        encoding="utf-8",
    )
    s = Settings(_env_file=env_file)
    assert s.is_remote() is True
    assert s.pgconnect_timeout == 25
    assert "sslmode=verify-full" in s.dsn()


def test_connect_caches_extension_check(monkeypatch: pytest.MonkeyPatch) -> None:
    executed: list[str] = []
    connect_kwargs: list[dict[str, object]] = []
    rows_to_return = [("vector",), ("pg_trgm",), ("unaccent",)]

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None):
            executed.append(sql.strip())

        def fetchall(self):
            return rows_to_return

    class _FakeConn:
        info = SimpleNamespace(host="ep-demo.aws.neon.tech", port=5432, dbname="rag_mcp")

        def cursor(self):
            return _FakeCursor()

        def commit(self):
            return None

        def rollback(self):
            return None

    def fake_connect(dsn: str, **kwargs: object):
        connect_kwargs.append({"dsn": dsn, **kwargs})
        return _FakeConn()

    monkeypatch.setattr(connection.psycopg, "connect", fake_connect)
    monkeypatch.setattr(connection, "register_vector", lambda _c: None)

    settings = Settings(
        pgdsn="postgresql://u:p@ep-demo.aws.neon.tech/rag_mcp?sslmode=verify-full",
        pgconnect_timeout=22,
    )
    connection.connect(settings)
    assert connect_kwargs[0]["connect_timeout"] == 22
    assert len(executed) == 1
    assert "SELECT extname FROM pg_extension" in executed[0]
    assert not any("CREATE EXTENSION" in q for q in executed)

    # Second connection hits cache: zero extension queries or DDL
    connection.connect(settings)
    assert len(executed) == 1


def test_connect_creates_missing_extensions_once(monkeypatch: pytest.MonkeyPatch) -> None:
    executed: list[str] = []
    commits = 0

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None):
            executed.append(sql.strip())

        def fetchall(self):
            return [("vector",)]

    class _FakeConn:
        info = SimpleNamespace(host="ep-new.aws.neon.tech", port=5432, dbname="rag_mcp")

        def cursor(self):
            return _FakeCursor()

        def commit(self):
            nonlocal commits
            commits += 1

        def rollback(self):
            return None

    monkeypatch.setattr(connection.psycopg, "connect", lambda *a, **kw: _FakeConn())
    monkeypatch.setattr(connection, "register_vector", lambda _c: None)

    connection.connect(Settings(pgdsn="postgresql://u:p@ep-new.aws.neon.tech/rag_mcp"))
    assert "CREATE EXTENSION IF NOT EXISTS pg_trgm;" in executed
    assert "CREATE EXTENSION IF NOT EXISTS unaccent;" in executed
    assert "CREATE EXTENSION IF NOT EXISTS vector;" not in executed
    assert commits == 1


def test_run_rag_status_uses_conn_info_without_leaking_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_pw = "super_secret_neon_password_123"

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, *_args):
            return None

        def fetchone(self):
            return (None,)

    class _FakeConn:
        info = SimpleNamespace(host="ep-status.aws.neon.tech", port=5432, dbname="neondb")

        def cursor(self):
            return _FakeCursor()

        def rollback(self):
            return None

        def close(self):
            return None

    import pgvector_hybrid_rag_mcp.tools as tools_mod

    monkeypatch.setattr(tools_mod, "connect", lambda _s: _FakeConn())
    monkeypatch.setattr(tools_mod, "get_pgvector_version", lambda _c: "0.8.0")

    settings = Settings(
        pgdsn=f"postgresql://neondb_owner:{secret_pw}@ep-status.aws.neon.tech/neondb?sslmode=verify-full"
    )
    status = run_rag_status(AppContext.from_settings(settings))
    assert status["host"] == "ep-status.aws.neon.tech"
    assert status["port"] == 5432
    assert status["database"] == "neondb"
    assert status["pgvector_version"] == "0.8.0"
    assert secret_pw not in str(status)


def test_container_db_up_and_psql_block_remote_unless_bench(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(pgdsn="postgresql://u:p@ep-demo.aws.neon.tech/rag_mcp?sslmode=verify-full")

    with pytest.raises(RuntimeError, match="endpoint is remote"):
        container.db_up(settings)

    with pytest.raises(RuntimeError, match="endpoint is remote"):
        container.db_psql(settings)

    # Bench mode bypasses remote check and runs normally against local runtime
    monkeypatch.setattr(
        container.shutil, "which", lambda n: "/usr/bin/podman" if n == "podman" else None
    )
    monkeypatch.setattr(
        container.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="running\n", stderr=""),
    )
    res = container.db_up(settings, bench=True)
    assert res["bench"] is True
    assert res["action"] == "already_running"


def test_benchmark_settings_isolate_remote_dsn_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pgvector_hybrid_rag_mcp.benchmark.runner import _resolve_benchmark_settings
    from pgvector_hybrid_rag_mcp.cli import build_parser

    monkeypatch.setenv(
        "RAG_PGDSN",
        "postgresql://user:secret@ep-prod.aws.neon.tech/neondb?sslmode=verify-full",
    )
    monkeypatch.delenv("RAG_PGPORT", raising=False)
    monkeypatch.delenv("RAG_BENCH_HOST", raising=False)

    isolated = _resolve_benchmark_settings()
    assert isolated.pgdsn is None
    assert isolated.pghost == "127.0.0.1"
    assert isolated.pgport == 5433
    assert isolated.is_remote() is False

    remote_allowed = _resolve_benchmark_settings(allow_remote=True)
    assert remote_allowed.is_remote() is True

    monkeypatch.setenv("RAG_BENCH_HOST", "db.example.com")
    with pytest.raises(RuntimeError, match="is remote"):
        _resolve_benchmark_settings(allow_remote=False)

    parser = build_parser()
    assert parser.parse_args(["bench"]).allow_remote is False
    assert parser.parse_args(["bench", "--allow-remote"]).allow_remote is True
