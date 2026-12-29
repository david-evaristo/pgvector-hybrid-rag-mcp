"""Frontmatter-aware, heading-path Markdown chunker with accent folding."""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.DOTALL)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    heading_path: str
    source: str
    chunk_index: int
    char_len: int
    content: str
    search_text: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ParsedDocument:
    doc_id: str
    title: str
    frontmatter: dict[str, Any]
    tags: list[str]
    char_len: int
    chunks: list[Chunk]


def fold_accents(text: str) -> str:
    """Lowercase and strip Unicode combining marks for PT-BR/EN trigram search."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", fold_accents(text)).strip("-")
    return slug or "section"


def normalize_tags(raw_tags: Any) -> list[str]:
    """Normalize YAML tags from list/string into sorted unique lowercase values without '#'."""
    items: list[str] = []
    if isinstance(raw_tags, list):
        for elem in raw_tags:
            if elem is not None:
                items.append(str(elem))
    elif isinstance(raw_tags, str):
        for part in re.split(r"[\s,]+", raw_tags):
            if part.strip():
                items.append(part)
    normalized = {item.strip().lstrip("#").lower() for item in items if item.strip().lstrip("#")}
    return sorted(normalized)


def _json_safe(value: Any) -> Any:
    """Convert YAML-loaded values (like date/datetime/set) into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


def parse_frontmatter(text: str, source: str = "<string>") -> tuple[dict[str, Any], str]:
    """Extract and remove leading YAML frontmatter, tolerating malformed YAML gracefully."""
    if not text.startswith("---"):
        return {}, text
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    raw_yaml = match.group(1)
    body = text[match.end() :]
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        print(
            f"[warn] Ignoring malformed YAML frontmatter in {source}: {exc.__class__.__name__}",
            file=sys.stderr,
        )
        return {}, body
    if not isinstance(loaded, dict):
        return {}, body
    return _json_safe(loaded), body


def _split_words_with_overlap(words: list[str], max_words: int, overlap_words: int) -> list[str]:
    if len(words) <= max_words:
        return [" ".join(words)]
    step = max(1, max_words - overlap_words)
    windows: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return windows


def chunk_markdown(
    text: str,
    doc_id: str,
    source: str,
    *,
    chunk_id_prefix: str | None = None,
    max_words: int = 320,
    overlap_words: int = 45,
    strip_frontmatter: bool = True,
) -> ParsedDocument:
    """Parse Markdown frontmatter + headings into deterministic chunks with ``heading_path``."""
    frontmatter: dict[str, Any] = {}
    body_text = text
    if strip_frontmatter:
        frontmatter, body_text = parse_frontmatter(text, source=source)

    tags = normalize_tags(frontmatter.get("tags"))
    first_h1: str | None = None

    # Heading stack keyed by heading level (1..3)
    heading_stack: dict[int, str] = {}
    sections: list[tuple[str, str, list[str]]] = []
    current_section = "Intro"
    current_heading_path = "Intro"
    current_lines: list[str] = []

    for raw_line in body_text.splitlines():
        match = _HEADING_RE.match(raw_line)
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1 and first_h1 is None:
                first_h1 = heading

            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_section, current_heading_path, current_lines))

            # Clear deeper heading levels and set current level.
            for deeper in [lvl for lvl in heading_stack if lvl >= level]:
                del heading_stack[deeper]
            heading_stack[level] = heading

            current_section = heading
            current_heading_path = " > ".join(
                heading_stack[lvl] for lvl in sorted(heading_stack)
            )
            current_lines = []
        else:
            current_lines.append(raw_line)

    if "\n".join(current_lines).strip():
        sections.append((current_section, current_heading_path, current_lines))

    raw_title = frontmatter.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        title = raw_title.strip()
    elif first_h1:
        title = first_h1
    else:
        title = doc_id

    id_prefix = chunk_id_prefix or doc_id
    chunks: list[Chunk] = []
    seen_slugs: dict[str, int] = {}
    chunk_idx = 0
    for section, heading_path, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        words = body.split()
        windows = _split_words_with_overlap(words, max_words=max_words, overlap_words=overlap_words)
        base_slug = slugify(section)
        occ = seen_slugs.get(base_slug, 0) + 1
        seen_slugs[base_slug] = occ
        section_slug = base_slug if occ == 1 else f"{base_slug}-{occ}"
        for part_idx, window_text in enumerate(windows):
            content = window_text.strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{id_prefix}::{section_slug}::{part_idx}",
                    doc_id=doc_id,
                    section=section,
                    heading_path=heading_path,
                    source=source,
                    chunk_index=chunk_idx,
                    char_len=len(content),
                    content=content,
                    search_text=fold_accents(f"{heading_path} {content}"),
                )
            )
            chunk_idx += 1

    return ParsedDocument(
        doc_id=doc_id,
        title=title,
        frontmatter=frontmatter,
        tags=tags,
        char_len=len(text),
        chunks=chunks,
    )


def load_corpus(
    corpus_dir: Path,
    max_words: int = 320,
    overlap_words: int = 45,
) -> list[Chunk]:
    """Load and deterministically chunk all Markdown files in a flat benchmark corpus directory."""
    chunks: list[Chunk] = []
    for md_path in sorted(corpus_dir.glob("*.md")):
        doc_id = md_path.stem
        text = md_path.read_text(encoding="utf-8")
        parsed = chunk_markdown(
            text=text,
            doc_id=doc_id,
            source=md_path.name,
            max_words=max_words,
            overlap_words=overlap_words,
            strip_frontmatter=False,
        )
        chunks.extend(parsed.chunks)
    return chunks
