"""Configuration and private collection registry for pgvector-hybrid-rag-mcp."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_FTS_CONFIGS: frozenset[str] = frozenset({"portuguese", "english", "simple", "spanish"})
ALLOWED_CONTAINER_RUNTIMES: frozenset[str] = frozenset({"podman", "docker"})
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"
DEFAULT_EXCLUDES: list[str] = [".obsidian/**", ".trash/**", ".git/**", "07-Exports/**"]
DEFAULT_INCLUDE_EXTENSIONS: list[str] = [".md"]


class CollectionConfig(BaseModel):
    """Configuration for one indexed collection."""

    name: str = Field(..., min_length=1, max_length=100)
    path: Path
    fts_config: str = "portuguese"
    exclude_globs: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    include_extensions: list[str] = Field(
        default_factory=lambda: list(DEFAULT_INCLUDE_EXTENSIONS)
    )
    max_file_bytes: int = Field(default=524_288, ge=1024)

    @field_validator("fts_config")
    @classmethod
    def validate_fts_config(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in ALLOWED_FTS_CONFIGS:
            allowed = ", ".join(sorted(ALLOWED_FTS_CONFIGS))
            raise ValueError(f"Unsupported fts_config {value!r}; allowed: {allowed}")
        return normalized

    @field_validator("include_extensions")
    @classmethod
    def validate_include_extensions(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in value:
            ext = raw.strip().lower()
            if not ext:
                continue
            if not ext.startswith("."):
                ext = f".{ext}"
            if ext not in seen:
                seen.add(ext)
                normalized.append(ext)
        if not normalized:
            raise ValueError("include_extensions must contain at least one file extension")
        return normalized

    @field_validator("path")
    @classmethod
    def expand_path(cls, value: Path) -> Path:
        return value.expanduser()


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    pghost: str = "127.0.0.1"
    pgport: int = 5434
    pgdatabase: str = "rag_mcp"
    pguser: str = "rag_mcp"
    pgpassword: str = "rag_mcp_local_only"
    pgimage: str = "docker.io/pgvector/pgvector:pg17"
    pgcontainer: str = "pgvector-hybrid-rag-db"
    pgvolume: str = "pgvector-hybrid-rag-data"
    bench_container: str = "pgvector-hybrid-rag-bench"
    bench_port: int = 5433
    container_runtime: str | None = None

    @field_validator("container_runtime")
    @classmethod
    def validate_container_runtime(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not normalized:
            return None
        if normalized not in ALLOWED_CONTAINER_RUNTIMES:
            allowed = ", ".join(sorted(ALLOWED_CONTAINER_RUNTIMES))
            raise ValueError(f"Unsupported container_runtime {value!r}; allowed: {allowed}")
        return normalized

    embed_model: str = DEFAULT_EMBED_MODEL
    rerank_model: str = DEFAULT_RERANK_MODEL
    cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "pgvector-hybrid-rag-mcp" / "fastembed"
    )
    collections_file: Path = Field(
        default_factory=lambda: Path.home()
        / ".config"
        / "pgvector-hybrid-rag-mcp"
        / "collections.toml"
    )
    default_collection: str | None = None
    batch_size: int = Field(default=24, ge=1, le=256)

    def dsn(self) -> str:
        return (
            f"host={self.pghost} port={self.pgport} dbname={self.pgdatabase} "
            f"user={self.pguser} password={self.pgpassword}"
        )


def load_collections(settings: Settings) -> tuple[dict[str, CollectionConfig], str | None]:
    """Load collections from TOML file (outside repo), falling back to single-collection env vars.

    Returns ``(collections_by_name, default_collection_name)``.
    """
    collections: dict[str, CollectionConfig] = {}
    default_name = settings.default_collection
    cfg_path = settings.collections_file.expanduser()

    if cfg_path.is_file():
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        if default_name is None and isinstance(data.get("default_collection"), str):
            default_name = data["default_collection"]
        raw_cols = data.get("collections", {})
        if isinstance(raw_cols, dict):
            for name, raw in raw_cols.items():
                if not isinstance(raw, dict):
                    continue
                collections[name] = CollectionConfig(
                    name=name,
                    path=Path(raw["path"]),
                    fts_config=raw.get("fts_config", "portuguese"),
                    exclude_globs=raw.get("exclude_globs", list(DEFAULT_EXCLUDES)),
                    include_extensions=raw.get(
                        "include_extensions", list(DEFAULT_INCLUDE_EXTENSIONS)
                    ),
                    max_file_bytes=raw.get("max_file_bytes", 524_288),
                )

    env_name = os.environ.get("RAG_COLLECTION_NAME")
    env_path = os.environ.get("RAG_COLLECTION_PATH")
    if env_name and env_path and env_name not in collections:
        collections[env_name] = CollectionConfig(
            name=env_name,
            path=Path(env_path),
            fts_config=os.environ.get("RAG_COLLECTION_FTS_CONFIG", "portuguese"),
        )
        if default_name is None:
            default_name = env_name

    if default_name is None and len(collections) == 1:
        default_name = next(iter(collections))

    return collections, default_name


def resolve_collection_name(
    requested: str | None,
    collections: dict[str, CollectionConfig],
    default_name: str | None,
) -> str:
    """Resolve a requested collection name or default, failing clearly if ambiguous/missing."""
    if requested:
        return requested
    if default_name:
        return default_name
    if len(collections) == 1:
        return next(iter(collections))
    available = ", ".join(sorted(collections)) or "none"
    raise ValueError(
        f"Collection name is required (configured: {available}). "
        "Pass collection=... or set default_collection in collections.toml."
    )


def resolve_collection_names(
    requested: str | None,
    collections_arg: list[str] | None,
    collections: dict[str, CollectionConfig],
    default_name: str | None,
) -> list[str]:
    """Resolve single, explicit list, or wildcard ('all' / '*') collection names."""
    if collections_arg:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in collections_arg:
            name = raw.strip()
            if not name:
                continue
            if name.lower() in {"all", "*"}:
                if not collections:
                    raise ValueError("No collections are configured in collections.toml.")
                return sorted(collections)
            if name not in seen:
                seen.add(name)
                cleaned.append(name)
        if cleaned:
            return cleaned

    if requested and requested.strip().lower() in {"all", "*"}:
        if not collections:
            raise ValueError("No collections are configured in collections.toml.")
        return sorted(collections)

    return [resolve_collection_name(requested, collections, default_name)]
