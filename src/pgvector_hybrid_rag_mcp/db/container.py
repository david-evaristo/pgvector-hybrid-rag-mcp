"""Container lifecycle management (Podman/Docker) for the CLI only.

This module is intentionally NOT imported by ``server.py`` or ``tools.py`` so
the MCP server never exposes host container-management capabilities.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
import sys
import time
from typing import Any

from pgvector_hybrid_rag_mcp.config import ALLOWED_CONTAINER_RUNTIMES, Settings

_RUNTIME_ORDER: tuple[str, ...] = ("podman", "docker")


def resolve_runtime(
    override: str | None = None,
    settings: Settings | None = None,
) -> tuple[str, str]:
    """Resolve the container runtime name and executable path.

    Returns ``(runtime_name, runtime_executable)``.
    """
    requested = override if override is not None else (
        settings.container_runtime if settings is not None else None
    )
    if requested is not None:
        normalized = requested.strip().lower()
        if normalized:
            if normalized not in ALLOWED_CONTAINER_RUNTIMES:
                allowed = ", ".join(sorted(ALLOWED_CONTAINER_RUNTIMES))
                raise ValueError(f"Unsupported container runtime {requested!r}; allowed: {allowed}")
            binary = shutil.which(normalized)
            if binary is None:
                raise RuntimeError(
                    f"Container runtime {normalized!r} was not found in PATH."
                )
            return normalized, binary

    for candidate in _RUNTIME_ORDER:
        binary = shutil.which(candidate)
        if binary is not None:
            return candidate, binary

    raise RuntimeError("No supported container runtime found in PATH (tried: podman, docker).")


def _bind_host(host: str) -> str:
    """Normalize 'localhost' to '127.0.0.1' because Podman/Docker -p requires an IP literal."""
    cleaned = host.strip()
    if cleaned.lower() == "localhost":
        return "127.0.0.1"
    return cleaned


def _mask_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _run_checked(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    secret_to_mask: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a container command without exposing argv or secrets on failure."""
    proc = subprocess.run(  # nosec B603
        cmd,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        detail = _mask_secret((proc.stderr or proc.stdout).strip(), secret_to_mask)
        msg = f"Container command failed (exit {proc.returncode})"
        if detail:
            msg = f"{msg}: {detail}"
        raise RuntimeError(msg)
    return proc


def _target_profile(settings: Settings, *, bench: bool) -> tuple[str, int, str | None]:
    if bench:
        return settings.bench_container, settings.bench_port, None
    return settings.pgcontainer, settings.pgport, settings.pgvolume


def _inspect_state(runtime_bin: str, container_name: str) -> str | None:
    proc = subprocess.run(  # nosec B603
        [runtime_bin, "inspect", "--format", "{{.State.Status}}", container_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    state = proc.stdout.strip().lower()
    return state or None


def _ensure_volume(runtime_bin: str, volume_name: str) -> None:
    check = subprocess.run(  # nosec B603
        [runtime_bin, "volume", "inspect", volume_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode == 0:
        return
    _run_checked([runtime_bin, "volume", "create", volume_name])


def _wait_ready(
    runtime_bin: str,
    container_name: str,
    user: str,
    database: str,
    timeout_s: int,
    *,
    secret_to_mask: str | None = None,
) -> None:
    attempts = max(1, timeout_s)
    for _ in range(attempts):
        probe = subprocess.run(  # nosec B603
            [runtime_bin, "exec", container_name, "pg_isready", "-U", user, "-d", database],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return
        time.sleep(1.0)

    logs_proc = subprocess.run(  # nosec B603
        [runtime_bin, "logs", "--tail", "20", container_name],
        capture_output=True,
        text=True,
        check=False,
    )
    tail = _mask_secret((logs_proc.stdout + logs_proc.stderr).strip(), secret_to_mask)
    detail = f"\nRecent container logs:\n{tail}" if tail else ""
    raise RuntimeError(
        f"Timed out waiting for PostgreSQL readiness in {container_name!r} "
        f"after {attempts}s.{detail}"
    )


def _container_status_dict(
    runtime_bin: str,
    settings: Settings,
    *,
    bench: bool,
) -> dict[str, Any]:
    container, port, volume = _target_profile(settings, bench=bench)
    state = _inspect_state(runtime_bin, container)
    return {
        "container": container,
        "volume": volume,
        "host": settings.pghost,
        "port": port,
        "database": settings.pgdatabase,
        "exists": state is not None,
        "state": state if state is not None else "not_found",
        "running": state == "running",
    }


def _ensure_local_target(settings: Settings, *, bench: bool) -> None:
    if not bench and settings.is_remote():
        raise RuntimeError(
            "Configured PostgreSQL endpoint is remote (RAG_PGDSN / RAG_PGHOST). "
            "'pgvector-rag db' only manages local containers; pass --bench for the "
            "ephemeral benchmark DB or unset RAG_PGDSN to manage the local container."
        )


def db_up(
    settings: Settings,
    *,
    runtime: str | None = None,
    bench: bool = False,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Ensure the persistent or ephemeral benchmark PostgreSQL container is running."""
    _ensure_local_target(settings, bench=bench)
    rt_name, rt_bin = resolve_runtime(runtime, settings)
    container, port, volume = _target_profile(settings, bench=bench)
    state = _inspect_state(rt_bin, container)

    if state == "running":
        return {
            "runtime": rt_name,
            "bench": bench,
            "container": container,
            "volume": volume,
            "host": settings.pghost,
            "port": port,
            "database": settings.pgdatabase,
            "action": "already_running",
            "state": "running",
        }

    bind_host = _bind_host(settings.pghost)
    child_env = {**os.environ, "POSTGRES_PASSWORD": settings.pgpassword}

    if bench:
        if state is not None:
            _run_checked([rt_bin, "rm", "-f", container], secret_to_mask=settings.pgpassword)
        run_cmd = [
            rt_bin,
            "run",
            "-d",
            "--rm",
            "--name",
            container,
            "-p",
            f"{bind_host}:{port}:5432",
            "-e",
            f"POSTGRES_USER={settings.pguser}",
            "-e",
            "POSTGRES_PASSWORD",
            "-e",
            f"POSTGRES_DB={settings.pgdatabase}",
            settings.pgimage,
        ]
        _run_checked(run_cmd, env=child_env, secret_to_mask=settings.pgpassword)
        _wait_ready(
            rt_bin,
            container,
            settings.pguser,
            settings.pgdatabase,
            timeout_s,
            secret_to_mask=settings.pgpassword,
        )
        action = "created"
    elif state is not None:
        _run_checked([rt_bin, "start", container], secret_to_mask=settings.pgpassword)
        _wait_ready(
            rt_bin,
            container,
            settings.pguser,
            settings.pgdatabase,
            timeout_s,
            secret_to_mask=settings.pgpassword,
        )
        action = "started"
    else:
        if volume is None:
            raise RuntimeError("Persistent volume name must be configured.")
        _ensure_volume(rt_bin, volume)
        run_cmd = [
            rt_bin,
            "run",
            "-d",
            "--name",
            container,
            "-p",
            f"{bind_host}:{port}:5432",
            "-v",
            f"{volume}:/var/lib/postgresql/data",
            "-e",
            f"POSTGRES_USER={settings.pguser}",
            "-e",
            "POSTGRES_PASSWORD",
            "-e",
            f"POSTGRES_DB={settings.pgdatabase}",
            settings.pgimage,
        ]
        _run_checked(run_cmd, env=child_env, secret_to_mask=settings.pgpassword)
        _wait_ready(
            rt_bin,
            container,
            settings.pguser,
            settings.pgdatabase,
            timeout_s,
            secret_to_mask=settings.pgpassword,
        )
        action = "created"

    return {
        "runtime": rt_name,
        "bench": bench,
        "container": container,
        "volume": volume,
        "host": settings.pghost,
        "port": port,
        "database": settings.pgdatabase,
        "action": action,
        "state": "running",
    }


def db_down(
    settings: Settings,
    *,
    runtime: str | None = None,
    bench: bool = False,
) -> dict[str, Any]:
    """Stop the persistent (volume preserved) or ephemeral benchmark container."""
    rt_name, rt_bin = resolve_runtime(runtime, settings)
    container, port, volume = _target_profile(settings, bench=bench)
    state = _inspect_state(rt_bin, container)

    if state is None:
        action = "not_found"
        final_state = "not_found"
    elif state != "running":
        if bench:
            _run_checked([rt_bin, "rm", "-f", container], secret_to_mask=settings.pgpassword)
            action = "removed"
            final_state = "removed"
        else:
            action = "already_stopped"
            final_state = state
    else:
        _run_checked([rt_bin, "stop", container], secret_to_mask=settings.pgpassword)
        action = "stopped"
        final_state = "removed" if bench else "stopped"

    return {
        "runtime": rt_name,
        "bench": bench,
        "container": container,
        "volume": volume,
        "host": settings.pghost,
        "port": port,
        "database": settings.pgdatabase,
        "action": action,
        "state": final_state,
    }


def db_status(
    settings: Settings,
    *,
    runtime: str | None = None,
    bench: bool = False,
) -> dict[str, Any]:
    """Inspect container status for the persistent and/or ephemeral benchmark profiles."""
    rt_name, rt_bin = resolve_runtime(runtime, settings)
    result: dict[str, Any] = {"runtime": rt_name}
    if bench:
        result["bench"] = _container_status_dict(rt_bin, settings, bench=True)
    else:
        result["persistent"] = _container_status_dict(rt_bin, settings, bench=False)
        result["bench"] = _container_status_dict(rt_bin, settings, bench=True)
    return result


def db_psql(
    settings: Settings,
    *,
    runtime: str | None = None,
    bench: bool = False,
    psql_args: list[str] | None = None,
) -> int:
    """Open an interactive psql session or execute psql arguments inside the container."""
    _ensure_local_target(settings, bench=bench)
    _rt_name, rt_bin = resolve_runtime(runtime, settings)
    container, _port, _volume = _target_profile(settings, bench=bench)
    state = _inspect_state(rt_bin, container)
    if state != "running":
        hint = "pgvector-rag db up --bench" if bench else "pgvector-rag db up"
        raise RuntimeError(
            f"Container {container!r} is not running (state: {state or 'not_found'}). "
            f"Start it with '{hint}'."
        )

    clean_args = list(psql_args or [])
    if clean_args and clean_args[0] == "--":
        clean_args = clean_args[1:]

    tty_flags = ["-it"] if (sys.stdin.isatty() and sys.stdout.isatty()) else ["-i"]
    cmd = [
        rt_bin,
        "exec",
        *tty_flags,
        container,
        "psql",
        "-U",
        settings.pguser,
        "-d",
        settings.pgdatabase,
        *clean_args,
    ]
    proc = subprocess.run(cmd, check=False)  # nosec B603
    return proc.returncode
