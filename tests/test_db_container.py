"""Offline unit tests for CLI container lifecycle management (`pgvector-rag db`)."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock

import pytest

from pgvector_hybrid_rag_mcp.cli import build_parser
from pgvector_hybrid_rag_mcp.config import Settings
from pgvector_hybrid_rag_mcp.db import container
from pgvector_hybrid_rag_mcp.server import create_server


def _completed(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _which_only(runtime: str):
    return lambda name: f"/usr/bin/{runtime}" if name == runtime else None


def test_settings_container_runtime_validation() -> None:
    assert Settings(container_runtime=None).container_runtime is None
    assert Settings(container_runtime="   ").container_runtime is None
    assert Settings(container_runtime="Podman").container_runtime == "podman"
    assert Settings(container_runtime="docker").container_runtime == "docker"
    with pytest.raises(ValueError, match="Unsupported container_runtime"):
        Settings(container_runtime="nerdctl")


def test_resolve_runtime_prefers_podman_then_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        container.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"podman", "docker"} else None,
    )
    assert container.resolve_runtime() == ("podman", "/usr/bin/podman")

    monkeypatch.setattr(
        container.shutil,
        "which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )
    assert container.resolve_runtime() == ("docker", "/usr/bin/docker")


def test_resolve_runtime_override_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        container.shutil,
        "which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )
    assert container.resolve_runtime(override="docker") == ("docker", "/usr/bin/docker")
    assert container.resolve_runtime(settings=Settings(container_runtime="docker")) == (
        "docker",
        "/usr/bin/docker",
    )

    with pytest.raises(ValueError, match="Unsupported container runtime"):
        container.resolve_runtime(override="lxc")

    with pytest.raises(RuntimeError, match="was not found in PATH"):
        container.resolve_runtime(override="podman")

    monkeypatch.setattr(container.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="No supported container runtime"):
        container.resolve_runtime()


def test_db_up_already_running(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return _completed(0, stdout="running\n")

    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)

    settings = Settings(pgpassword="super-secret-value")
    result = container.db_up(settings)
    assert result["action"] == "already_running"
    assert result["state"] == "running"
    assert "super-secret-value" not in str(result)
    assert calls == [
        ["/usr/bin/podman", "inspect", "--format", "{{.State.Status}}", settings.pgcontainer]
    ]


def test_db_up_starts_existing_stopped_container(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1] == "inspect":
            return _completed(0, stdout="exited\n")
        return _completed(0)

    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)

    settings = Settings()
    result = container.db_up(settings, timeout_s=5)
    assert result["action"] == "started"
    assert result["state"] == "running"
    assert calls[1] == ["/usr/bin/podman", "start", settings.pgcontainer]
    assert calls[2][:4] == ["/usr/bin/podman", "exec", settings.pgcontainer, "pg_isready"]


def test_db_up_creates_persistent_container_and_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    envs: list[dict[str, str] | None] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        env = kwargs.get("env")
        envs.append(env if isinstance(env, dict) else None)
        if cmd[1] == "inspect":
            return _completed(1, stderr="no such container")
        if cmd[1:3] == ["volume", "inspect"]:
            return _completed(1, stderr="no such volume")
        return _completed(0)

    monkeypatch.setattr(container.shutil, "which", _which_only("docker"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)

    settings = Settings(
        pghost="localhost",
        pgport=5440,
        pgvolume="custom-vol",
        pgcontainer="custom-db",
        pgpassword="top-secret-password",
    )
    result = container.db_up(settings, timeout_s=5)
    assert result["action"] == "created"
    assert result["runtime"] == "docker"
    assert result["volume"] == "custom-vol"
    assert calls[2][1:] == ["volume", "create", "custom-vol"]
    run_cmd = calls[3]
    assert run_cmd[:3] == ["/usr/bin/docker", "run", "-d"]
    assert "--rm" not in run_cmd
    assert "127.0.0.1:5440:5432" in run_cmd
    assert "custom-vol:/var/lib/postgresql/data" in run_cmd
    assert "POSTGRES_PASSWORD" in run_cmd
    assert all("top-secret-password" not in arg for arg in run_cmd)
    run_env = envs[3]
    assert run_env is not None
    assert run_env["POSTGRES_PASSWORD"] == "top-secret-password"
    assert settings.pgpassword not in str(result)


def test_db_up_masks_password_on_run_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "must-not-leak-999"

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "inspect":
            return _completed(1, stderr="no such container")
        if cmd[1:3] == ["volume", "inspect"]:
            return _completed(0)
        if cmd[1] == "run":
            return _completed(125, stderr=f"Error binding port with {secret}")
        return _completed(0)

    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)

    settings = Settings(pgpassword=secret)
    with pytest.raises(RuntimeError, match="exit 125") as exc_info:
        container.db_up(settings, timeout_s=2)

    msg = str(exc_info.value)
    assert "[REDACTED]" in msg
    assert secret not in msg


def test_db_up_bench_uses_rm_and_bench_port(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1] == "inspect":
            return _completed(0, stdout="exited\n")
        return _completed(0)

    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)

    settings = Settings(bench_container="rag-bench", bench_port=5499)
    result = container.db_up(settings, bench=True, timeout_s=5)
    assert result["action"] == "created"
    assert result["bench"] is True
    assert result["port"] == 5499
    assert result["volume"] is None
    assert calls[1] == ["/usr/bin/podman", "rm", "-f", "rag-bench"]
    run_cmd = calls[2]
    assert "--rm" in run_cmd
    assert "127.0.0.1:5499:5432" in run_cmd
    assert "-v" not in run_cmd


def test_db_up_timeout_raises_without_leaking_password(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "ultra-secret-password-123"

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "inspect":
            return _completed(0, stdout="exited\n")
        if cmd[1] == "exec":
            return _completed(1)
        if cmd[1] == "logs":
            return _completed(0, stdout="database system is starting up\n")
        return _completed(0)

    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)
    monkeypatch.setattr(container.time, "sleep", lambda _s: None)

    settings = Settings(pgpassword=secret)
    with pytest.raises(RuntimeError, match="Timed out waiting for PostgreSQL") as exc_info:
        container.db_up(settings, timeout_s=2)

    msg = str(exc_info.value)
    assert "database system is starting up" in msg
    assert secret not in msg


def test_db_down_states(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    settings = Settings()

    # Not found
    monkeypatch.setattr(container.subprocess, "run", lambda _cmd, **_kw: _completed(1))
    assert container.db_down(settings)["action"] == "not_found"

    # Already stopped persistent
    monkeypatch.setattr(
        container.subprocess, "run", lambda _cmd, **_kw: _completed(0, stdout="exited\n")
    )
    res_stopped = container.db_down(settings)
    assert res_stopped["action"] == "already_stopped"
    assert res_stopped["state"] == "exited"

    # Already stopped bench -> force-removed
    bench_rm_calls: list[list[str]] = []

    def run_rm(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        bench_rm_calls.append(cmd)
        return _completed(0, stdout="exited\n") if cmd[1] == "inspect" else _completed(0)

    monkeypatch.setattr(container.subprocess, "run", run_rm)
    res_bench_rm = container.db_down(settings, bench=True)
    assert res_bench_rm["action"] == "removed"
    assert res_bench_rm["state"] == "removed"
    assert bench_rm_calls[-1] == ["/usr/bin/podman", "rm", "-f", settings.bench_container]

    # Running persistent -> stopped
    def run_stop(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        return _completed(0, stdout="running\n") if cmd[1] == "inspect" else _completed(0)

    monkeypatch.setattr(container.subprocess, "run", run_stop)
    res_pers = container.db_down(settings)
    assert res_pers["action"] == "stopped"
    assert res_pers["state"] == "stopped"

    # Running bench -> removed
    res_bench = container.db_down(settings, bench=True)
    assert res_bench["action"] == "stopped"
    assert res_bench["state"] == "removed"


def test_db_status_persistent_and_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings()

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        name = cmd[-1]
        if name == settings.pgcontainer:
            return _completed(0, stdout="running\n")
        return _completed(1)

    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)

    status = container.db_status(settings)
    assert status["runtime"] == "podman"
    assert status["persistent"]["running"] is True
    assert status["persistent"]["state"] == "running"
    assert status["bench"]["running"] is False
    assert status["bench"]["state"] == "not_found"

    bench_only = container.db_status(settings, bench=True)
    assert "persistent" not in bench_only
    assert bench_only["bench"]["container"] == settings.bench_container


def test_db_psql_tty_pipe_and_stopped_error(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings()
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1] == "inspect":
            return _completed(0, stdout="running\n")
        return _completed(returncode=7)

    monkeypatch.setattr(container.shutil, "which", _which_only("podman"))
    monkeypatch.setattr(container.subprocess, "run", fake_run)

    # Non-TTY mode (-i) + strips leading "--"
    monkeypatch.setattr(container.sys, "stdin", MagicMock(isatty=lambda: False))
    monkeypatch.setattr(container.sys, "stdout", MagicMock(isatty=lambda: False))
    rc = container.db_psql(settings, psql_args=["--", "-c", "SELECT 1;"])
    assert rc == 7
    assert calls[-1] == [
        "/usr/bin/podman",
        "exec",
        "-i",
        settings.pgcontainer,
        "psql",
        "-U",
        settings.pguser,
        "-d",
        settings.pgdatabase,
        "-c",
        "SELECT 1;",
    ]

    # TTY mode (-it)
    monkeypatch.setattr(container.sys, "stdin", MagicMock(isatty=lambda: True))
    monkeypatch.setattr(container.sys, "stdout", MagicMock(isatty=lambda: True))
    container.db_psql(settings)
    assert calls[-1][2] == "-it"

    # Stopped container raises helpful error
    monkeypatch.setattr(
        container.subprocess, "run", lambda _cmd, **_kw: _completed(0, stdout="exited\n")
    )
    with pytest.raises(RuntimeError, match="pgvector-rag db up"):
        container.db_psql(settings)
    with pytest.raises(RuntimeError, match="pgvector-rag db up --bench"):
        container.db_psql(settings, bench=True)


def test_cli_db_parser_and_aliases() -> None:
    parser = build_parser()
    assert parser.parse_args(["db", "up"]).db_command == "up"
    assert parser.parse_args(["db", "start"]).db_command == "start"
    assert parser.parse_args(["db", "down", "--bench"]).bench is True
    assert parser.parse_args(["db", "stop", "--runtime", "docker"]).runtime == "docker"
    assert parser.parse_args(["db", "status", "--json"]).json is True
    psql_args = parser.parse_args(["db", "psql", "--", "-c", "SELECT 1;"])
    assert psql_args.db_command == "psql"
    assert psql_args.psql_args == ["--", "-c", "SELECT 1;"]


@pytest.mark.asyncio
async def test_mcp_server_does_not_expose_container_tools() -> None:
    mcp = create_server()
    tools = await mcp.list_tools()
    tool_names = {tool.name for tool in tools}
    assert tool_names == {
        "rag_search",
        "rag_get_document",
        "rag_list_collections",
        "rag_status",
        "rag_ingest",
        "rag_explain",
    }
