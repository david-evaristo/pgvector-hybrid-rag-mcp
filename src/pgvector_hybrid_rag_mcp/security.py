"""Fail-closed path containment, glob exclusion, and secret-file blocking."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

_SENSITIVE_FILENAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\.env(\..+)?$", re.IGNORECASE),
    re.compile(r"\.(pem|key|p12|pfx|jks|keystore)$", re.IGNORECASE),
    re.compile(r"^id_(rsa|dsa|ecdsa|ed25519)(\..+)?$", re.IGNORECASE),
    re.compile(r"(secret|credential)", re.IGNORECASE),
)


def is_sensitive_path(rel_path: str | Path) -> bool:
    """Return True if any path segment or filename matches a sensitive-file pattern."""
    parts = Path(rel_path).parts
    if not parts:
        return False
    filename = parts[-1]
    if any(pat.search(filename) for pat in _SENSITIVE_FILENAME_PATTERNS):
        return True
    for part in parts[:-1]:
        lowered = part.lower()
        if lowered in {".ssh", ".gnupg", ".aws"}:
            return True
    return False


def resolve_within_root(root: Path, rel_path: str | Path) -> Path:
    """Resolve ``rel_path`` under ``root``, rejecting traversal, symlink escapes, and secrets."""
    root_resolved = root.expanduser().resolve()
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ValueError(f"Absolute paths are not allowed: {rel_path!r}")
    if is_sensitive_path(rel):
        raise ValueError(f"Access to sensitive path is blocked: {rel_path!r}")

    target_resolved = (root_resolved / rel).resolve()
    try:
        resolved_rel = target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes collection root: {rel_path!r}") from exc

    if is_sensitive_path(resolved_rel):
        raise ValueError(f"Resolved symlink points to a sensitive path: {rel_path!r}")
    return target_resolved


def _strip_dot_slash(path: str) -> str:
    posix = path.replace("\\", "/")
    while posix.startswith("./"):
        posix = posix[2:]
    return posix.lstrip("/")


def should_exclude(rel_path: str, exclude_globs: list[str]) -> bool:
    """Match a POSIX relative path against exclude globs, handling recursive ``dir/**`` patterns."""
    posix = _strip_dot_slash(rel_path)
    segments = posix.split("/")
    for raw_pattern in exclude_globs:
        pattern = _strip_dot_slash(raw_pattern)
        # Match "**/<segment>/**" at root or any nested directory depth.
        if pattern.startswith("**/") and pattern.endswith("/**"):
            target = pattern[3:-3].strip("/")
            if target and "/" not in target and target in segments:
                return True
        if pattern.endswith("/**"):
            prefix = pattern[:-3].rstrip("/")
            if prefix and (posix == prefix or posix.startswith(prefix + "/")):
                return True
        if fnmatch.fnmatch(posix, pattern):
            return True
        if pattern.startswith("**/") and fnmatch.fnmatch(posix, pattern[3:]):
            return True
    return False
