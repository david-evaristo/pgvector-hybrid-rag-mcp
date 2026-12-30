"""Fail-closed multi-format document extraction (Markdown, configs/text, code, PDF)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from pgvector_hybrid_rag_mcp.core.chunker import (
    ParsedDocument,
    chunk_code,
    chunk_markdown,
    chunk_pages,
    chunk_plaintext,
    parse_frontmatter,
)

MARKDOWN_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown"})
CODE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".css", ".html"}
)
PLAINTEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".sql",
        ".sh",
        ".zsh",
        ".bash",
        ".csv",
        ".tsv",
        ".base",
        ".ini",
        ".cfg",
    }
)
PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
SUPPORTED_EXTENSIONS: frozenset[str] = (
    MARKDOWN_EXTENSIONS | CODE_EXTENSIONS | PLAINTEXT_EXTENSIONS | PDF_EXTENSIONS
)


def is_binary_bytes(raw: bytes, sample_size: int = 8192) -> bool:
    """Return True when the sample header contains a NUL byte indicating binary content."""
    return b"\x00" in raw[:sample_size]


def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Extract non-empty text pages from a PDF using optional ``pypdf`` (lazy-imported)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "Optional PDF support is not installed. Run: uv sync --extra pdf"
        ) from exc

    pages: list[tuple[int, str]] = []
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            print(f"[warn] Skipping encrypted PDF: {path.name}", file=sys.stderr)
            return []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").replace("\x00", "").strip()
            if text:
                pages.append((page_num, text))
    except Exception as exc:
        print(
            f"[warn] Failed to extract PDF {path.name}: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        return []
    return pages


def extract_document(
    abs_path: Path,
    rel_path: str,
    collection_name: str,
    *,
    max_words: int = 320,
    overlap_words: int = 45,
) -> ParsedDocument | None:
    """Dispatch fail-closed extraction by extension; return None for binary/unsupported files."""
    ext = abs_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return None

    doc_id = abs_path.stem
    chunk_id_prefix = f"{collection_name}::{rel_path}"

    if ext in PDF_EXTENSIONS:
        pages = extract_pdf_pages(abs_path)
        return chunk_pages(
            pages,
            doc_id=doc_id,
            source=rel_path,
            title=doc_id,
            chunk_id_prefix=chunk_id_prefix,
            max_words=max_words,
            overlap_words=overlap_words,
        )

    raw = abs_path.read_bytes()
    if is_binary_bytes(raw, sample_size=len(raw)):
        return None
    text = raw.decode("utf-8", errors="replace").replace("\x00", "")

    if ext in MARKDOWN_EXTENSIONS:
        return chunk_markdown(
            text=text,
            doc_id=doc_id,
            source=rel_path,
            chunk_id_prefix=chunk_id_prefix,
            max_words=max_words,
            overlap_words=overlap_words,
        )
    if ext in CODE_EXTENSIONS:
        return chunk_code(
            text=text,
            doc_id=doc_id,
            source=rel_path,
            title=doc_id,
            chunk_id_prefix=chunk_id_prefix,
            max_words=min(max_words, 280),
            overlap_words=min(overlap_words, 40),
        )
    return chunk_plaintext(
        text=text,
        doc_id=doc_id,
        source=rel_path,
        title=doc_id,
        chunk_id_prefix=chunk_id_prefix,
        max_words=max_words,
        overlap_words=overlap_words,
    )


def read_document_text(
    abs_path: Path,
    rel_path: str,
    *,
    max_file_bytes: int | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Read a document for ``rag_get_document`` returning ``(title, frontmatter, body)``."""
    ext = abs_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension {ext!r}: {rel_path}")

    if max_file_bytes is not None and abs_path.stat().st_size > max_file_bytes:
        raise ValueError(f"File exceeds max_file_bytes ({max_file_bytes}): {rel_path}")

    if ext in PDF_EXTENSIONS:
        pages = extract_pdf_pages(abs_path)
        body = "\n\n".join(f"--- Page {num} ---\n{txt}" for num, txt in pages)
        return abs_path.stem, {"pages_extracted": len(pages)}, body

    with abs_path.open("rb") as fh:
        head = fh.read(8192)
        if is_binary_bytes(head):
            raise ValueError(f"Refusing to read binary file: {rel_path}")
        raw = head + fh.read()

    if is_binary_bytes(raw, sample_size=len(raw)):
        raise ValueError(f"Refusing to read binary file: {rel_path}")
    text = raw.decode("utf-8", errors="replace").replace("\x00", "")

    if ext in MARKDOWN_EXTENSIONS:
        frontmatter, body = parse_frontmatter(text, source=rel_path)
        title = str(frontmatter.get("title") or abs_path.stem)
        return title, frontmatter, body

    return abs_path.stem, {}, text
