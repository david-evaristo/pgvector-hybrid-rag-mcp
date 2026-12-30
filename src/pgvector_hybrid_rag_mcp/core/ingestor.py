"""Incremental SHA-256 multi-format collection scanner and resumable batch ingestor."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import psycopg

from pgvector_hybrid_rag_mcp.config import CollectionConfig
from pgvector_hybrid_rag_mcp.core.chunker import ParsedDocument
from pgvector_hybrid_rag_mcp.core.extractors import (
    PDF_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    extract_document,
    is_binary_bytes,
)
from pgvector_hybrid_rag_mcp.db.repository import (
    PreparedChunk,
    PreparedDocument,
    analyze_tables,
    delete_documents,
    get_document_hashes,
    upsert_document_batch,
)
from pgvector_hybrid_rag_mcp.db.schema import ensure_schema, upsert_collection_meta
from pgvector_hybrid_rag_mcp.security import is_sensitive_path, resolve_within_root, should_exclude


class EmbedderLike(Protocol):
    model_name: str

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]: ...


@dataclass(frozen=True)
class FileCandidate:
    rel_path: str
    abs_path: Path
    sha256: str
    mtime: float
    size_bytes: int


@dataclass(frozen=True)
class SyncPlan:
    collection: str
    to_add: list[FileCandidate]
    to_update: list[FileCandidate]
    unchanged: list[str]
    to_delete: list[str]
    skipped_excluded: int
    skipped_oversized: int
    skipped_sensitive: int

    def summary_dict(self) -> dict[str, int]:
        return {
            "to_add": len(self.to_add),
            "to_update": len(self.to_update),
            "unchanged": len(self.unchanged),
            "to_delete": len(self.to_delete),
            "skipped_excluded": self.skipped_excluded,
            "skipped_oversized": self.skipped_oversized,
            "skipped_sensitive": self.skipped_sensitive,
        }


@dataclass(frozen=True)
class IngestReport:
    collection: str
    dry_run: bool
    rebuilt: bool
    added: int
    updated: int
    unchanged: int
    deleted: int
    chunks_written: int
    skipped_excluded: int
    skipped_oversized: int
    skipped_sensitive: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _folder_for_rel_path(rel_path: str) -> str:
    parts = rel_path.split("/")
    return parts[0] if len(parts) > 1 else ""


def plan_sync(
    collection_cfg: CollectionConfig,
    existing_hashes: dict[str, str],
    *,
    rebuild: bool = False,
) -> SyncPlan:
    """Scan a collection directory and compute an incremental SHA-256 sync plan."""
    root = collection_cfg.path.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Collection root does not exist or is not a directory: {root}")

    to_add: list[FileCandidate] = []
    to_update: list[FileCandidate] = []
    unchanged: list[str] = []
    seen_rel_paths: set[str] = set()
    skipped_excluded = 0
    skipped_oversized = 0
    skipped_sensitive = 0

    allowed_exts = set(collection_cfg.include_extensions)

    for dirpath, dirnames, filenames in os.walk(root):
        dir_rel = Path(dirpath).relative_to(root).as_posix()
        # Prune excluded directories early so we avoid traversing .obsidian/.git/.trash trees.
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            cand_dir = d if dir_rel == "." else f"{dir_rel}/{d}"
            if should_exclude(f"{cand_dir}/__probe__", collection_cfg.exclude_globs):
                skipped_excluded += 1
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            ext = Path(filename).suffix.lower()
            if ext not in allowed_exts:
                continue
            rel_path = filename if dir_rel == "." else f"{dir_rel}/{filename}"
            if should_exclude(rel_path, collection_cfg.exclude_globs):
                skipped_excluded += 1
                continue
            if is_sensitive_path(rel_path):
                skipped_sensitive += 1
                continue
            try:
                abs_path = resolve_within_root(root, rel_path)
            except ValueError:
                skipped_sensitive += 1
                continue
            if not abs_path.is_file():
                continue
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            stat = abs_path.stat()
            if stat.st_size > collection_cfg.max_file_bytes:
                skipped_oversized += 1
                continue

            raw = abs_path.read_bytes()
            if ext not in PDF_EXTENSIONS and is_binary_bytes(raw, sample_size=len(raw)):
                continue
            sha = _sha256_bytes(raw)
            seen_rel_paths.add(rel_path)

            candidate = FileCandidate(
                rel_path=rel_path,
                abs_path=abs_path,
                sha256=sha,
                mtime=stat.st_mtime,
                size_bytes=stat.st_size,
            )
            prev_sha = None if rebuild else existing_hashes.get(rel_path)
            if prev_sha is None:
                to_add.append(candidate)
            elif prev_sha != sha:
                to_update.append(candidate)
            else:
                unchanged.append(rel_path)

    to_delete = sorted(set(existing_hashes) - seen_rel_paths) if not rebuild else []
    return SyncPlan(
        collection=collection_cfg.name,
        to_add=to_add,
        to_update=to_update,
        unchanged=unchanged,
        to_delete=to_delete,
        skipped_excluded=skipped_excluded,
        skipped_oversized=skipped_oversized,
        skipped_sensitive=skipped_sensitive,
    )


def sync_collection(
    conn: psycopg.Connection,
    collection_cfg: CollectionConfig,
    embedder_factory: Callable[[], EmbedderLike],
    *,
    batch_size: int = 24,
    dry_run: bool = False,
    rebuild: bool = False,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> IngestReport:
    """Incrementally sync a Markdown collection into PostgreSQL + pgvector with batch commits."""
    t0 = time.perf_counter()

    # Check existing hashes only if tables exist already.
    existing_hashes: dict[str, str] = {}
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('public.documents');")
        row = cur.fetchone()
        has_docs_table = row is not None and row[0] is not None
    conn.rollback()

    if has_docs_table:
        existing_hashes = get_document_hashes(conn, collection_cfg.name)

    plan = plan_sync(collection_cfg, existing_hashes, rebuild=rebuild)
    if dry_run:
        return IngestReport(
            collection=collection_cfg.name,
            dry_run=True,
            rebuilt=rebuild,
            added=len(plan.to_add),
            updated=len(plan.to_update),
            unchanged=len(plan.unchanged),
            deleted=len(plan.to_delete),
            chunks_written=0,
            skipped_excluded=plan.skipped_excluded,
            skipped_oversized=plan.skipped_oversized,
            skipped_sensitive=plan.skipped_sensitive,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    pending = plan.to_add + plan.to_update
    total_chunks = 0
    deleted = 0

    if not pending and not plan.to_delete and not rebuild and has_docs_table:
        return IngestReport(
            collection=collection_cfg.name,
            dry_run=False,
            rebuilt=False,
            added=0,
            updated=0,
            unchanged=len(plan.unchanged),
            deleted=0,
            chunks_written=0,
            skipped_excluded=plan.skipped_excluded,
            skipped_oversized=plan.skipped_oversized,
            skipped_sensitive=plan.skipped_sensitive,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    embedder = embedder_factory()
    # Probe dimension only once (avoids hardcoding if user selects a 768-dim model).
    probe_dim = len(embedder.embed_texts(["dimension probe"], batch_size=1)[0])
    ensure_schema(conn, embed_dim=probe_dim)
    upsert_collection_meta(
        conn,
        name=collection_cfg.name,
        fts_config=collection_cfg.fts_config,
        embed_model=embedder.model_name,
        embed_dim=probe_dim,
        rebuild=rebuild,
    )

    total_files = len(pending)
    processed_files = 0

    for start in range(0, total_files, max(1, batch_size)):
        file_batch = pending[start : start + max(1, batch_size)]
        parsed_docs: list[tuple[FileCandidate, ParsedDocument]] = []
        texts_to_embed: list[str] = []

        for cand in file_batch:
            parsed = extract_document(
                cand.abs_path,
                cand.rel_path,
                collection_cfg.name,
            )
            if parsed is None:
                continue
            parsed_docs.append((cand, parsed))
            for ch in parsed.chunks:
                texts_to_embed.append(ch.index_text or f"{ch.heading_path}\n\n{ch.content}")

        embeddings = embedder.embed_texts(texts_to_embed, batch_size=32) if texts_to_embed else []
        emb_cursor = 0
        prepared_batch: list[PreparedDocument] = []
        for cand, parsed in parsed_docs:
            prep_chunks: list[PreparedChunk] = []
            for ch in parsed.chunks:
                prep_chunks.append(
                    PreparedChunk(
                        chunk_id=ch.chunk_id,
                        section=ch.section,
                        heading_path=ch.heading_path,
                        chunk_index=ch.chunk_index,
                        char_len=ch.char_len,
                        content=ch.content,
                        search_text=ch.search_text,
                        embedding=embeddings[emb_cursor],
                        header_text=ch.header_text,
                    )
                )
                emb_cursor += 1
            prepared_batch.append(
                PreparedDocument(
                    rel_path=cand.rel_path,
                    folder=_folder_for_rel_path(cand.rel_path),
                    title=parsed.title,
                    sha256=cand.sha256,
                    mtime=cand.mtime,
                    char_len=parsed.char_len,
                    frontmatter=parsed.frontmatter,
                    tags=parsed.tags,
                    chunks=prep_chunks,
                )
            )

        total_chunks += upsert_document_batch(
            conn,
            collection=collection_cfg.name,
            fts_config=collection_cfg.fts_config,
            batch=prepared_batch,
        )
        processed_files += len(file_batch)
        if progress_cb is not None:
            progress_cb(processed_files, total_files, total_chunks)

    if plan.to_delete:
        deleted = delete_documents(conn, collection_cfg.name, plan.to_delete)

    analyze_tables(conn)

    return IngestReport(
        collection=collection_cfg.name,
        dry_run=False,
        rebuilt=rebuild,
        added=len(plan.to_add),
        updated=len(plan.to_update),
        unchanged=len(plan.unchanged),
        deleted=deleted,
        chunks_written=total_chunks,
        skipped_excluded=plan.skipped_excluded,
        skipped_oversized=plan.skipped_oversized,
        skipped_sensitive=plan.skipped_sensitive,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
