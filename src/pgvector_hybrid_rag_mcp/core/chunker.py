"""Frontmatter-aware Markdown, plaintext, PDF-page, and source-code chunkers."""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
_FENCE_OPEN_RE = re.compile(r"^\s*(?:(`{3,})[^`]*$|(~{3,}).*$)")
_FENCE_CLOSE_RE = re.compile(r"^\s*([`~]{3,})\s*$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.DOTALL)
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CAMEL_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])|([a-z0-9])([A-Z])")
_CODE_BOUNDARY_RE = re.compile(
    r"^(?:"
    r"(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)|"
    r"class\s+([A-Za-z_][A-Za-z0-9_]*)|"
    r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"(?:export\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"(?:export\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=|"
    r"(?:export\s+)?(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\(|function\b)|"
    r"func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)|"
    r"type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)\b|"
    r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)|"
    r"(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)|"
    r"impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:]+\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)"
    r")"
)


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
    header_text: str = ""
    index_text: str = ""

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


def _split_identifiers(text: str) -> str:
    """Expand snake_case and camelCase identifiers with lowercase split tokens.

    Preserves the original identifier token so exact FTS queries keep matching.
    """

    def _expand(match: re.Match[str]) -> str:
        token = match.group(0)
        if "_" not in token and not _CAMEL_BOUNDARY_RE.search(token):
            return token
        parts: list[str] = []
        for piece in token.split("_"):
            if not piece:
                continue
            spaced = _CAMEL_BOUNDARY_RE.sub(
                lambda m: (
                    f"{m.group(1)} {m.group(2)}"
                    if m.group(1) is not None
                    else f"{m.group(3)} {m.group(4)}"
                ),
                piece,
            )
            parts.extend(p.lower() for p in spaced.split() if p)
        if not parts or (len(parts) <= 1 and parts == [token.lower()]):
            return token
        return f"{token} {' '.join(parts)}"

    return _IDENT_RE.sub(_expand, text)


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


def _extract_frontmatter_extras(frontmatter: dict[str, Any]) -> list[str]:
    extras: list[str] = []
    for key in ("summary", "description"):
        val = frontmatter.get(key)
        if isinstance(val, str) and val.strip():
            extras.append(val.strip())
    aliases = frontmatter.get("aliases")
    if isinstance(aliases, list):
        extras.extend(str(a).strip() for a in aliases if a is not None and str(a).strip())
    elif isinstance(aliases, str) and aliases.strip():
        extras.append(aliases.strip())
    return extras


def _split_lines_with_ranges(
    lines: list[str],
    start_line: int,
    max_words: int,
    overlap_words: int,
) -> list[tuple[int, int, str]]:
    """Split lines into word-bounded windows preserving 1-based inclusive line numbers."""
    total_lines = len(lines)
    if total_lines == 0:
        return []

    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return []

    windows: list[tuple[int, int, str]] = []
    idx = 0
    while idx < total_lines:
        cur_lines: list[str] = []
        word_count = 0
        win_start = idx
        while idx < total_lines:
            ln = lines[idx]
            ln_words = len(ln.split())
            if cur_lines and word_count + ln_words > max_words:
                break
            cur_lines.append(ln)
            word_count += ln_words
            idx += 1
            if word_count >= max_words:
                break

        block = "\n".join(cur_lines).strip()
        if block:
            s_line = start_line + win_start
            e_line = start_line + idx - 1
            if len(block.split()) > max_words:
                for sub_window in _split_words_with_overlap(
                    block.split(), max_words=max_words, overlap_words=overlap_words
                ):
                    windows.append((s_line, e_line, sub_window.strip()))
            else:
                windows.append((s_line, e_line, block))

        if idx >= total_lines:
            break

        # Walk back by overlap_words lines while guaranteeing forward progress.
        if overlap_words > 0:
            back = 0
            overlap_acc = 0
            for j in range(idx - 1, win_start, -1):
                overlap_acc += len(lines[j].split())
                back += 1
                if overlap_acc >= overlap_words:
                    break
            idx = max(win_start + 1, idx - back)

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
    """Parse Markdown frontmatter + H1-H4 headings (fence-aware) into deterministic chunks."""
    frontmatter: dict[str, Any] = {}
    body_text = text
    if strip_frontmatter:
        frontmatter, body_text = parse_frontmatter(text, source=source)

    tags = normalize_tags(frontmatter.get("tags"))
    first_h1: str | None = None

    heading_stack: dict[int, str] = {}
    sections: list[tuple[str, str, list[str]]] = []
    current_section = "Intro"
    current_heading_path = "Intro"
    current_lines: list[str] = []

    fence_char: str | None = None
    fence_len = 0

    for raw_line in body_text.splitlines():
        if fence_char is not None:
            close_match = _FENCE_CLOSE_RE.match(raw_line)
            if (
                close_match
                and close_match.group(1)[0] == fence_char
                and len(close_match.group(1)) >= fence_len
            ):
                fence_char = None
                fence_len = 0
            current_lines.append(raw_line)
            continue

        open_match = _FENCE_OPEN_RE.match(raw_line)
        if open_match:
            marker = open_match.group(1) or open_match.group(2)
            fence_char = marker[0]
            fence_len = len(marker)
            current_lines.append(raw_line)
            continue

        match = _HEADING_RE.match(raw_line)
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1 and first_h1 is None:
                first_h1 = heading

            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_section, current_heading_path, current_lines))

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

    fm_extras = _extract_frontmatter_extras(frontmatter) if strip_frontmatter else []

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
            header_parts = [heading_path]
            extra_parts: list[str] = []
            if title and title.lower() not in heading_path.lower():
                header_parts.append(title)
                extra_parts.append(title)
            if chunk_idx == 0 and fm_extras:
                header_parts.extend(fm_extras)
                extra_parts.extend(fm_extras)
            header_text = " ".join(header_parts).strip()
            index_text = f"{header_text}\n\n{content}" if header_text else content
            search_raw = f"{heading_path} {content}"
            if extra_parts:
                search_raw = f"{search_raw} {' '.join(extra_parts)}"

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
                    search_text=fold_accents(_split_identifiers(search_raw)),
                    header_text=header_text,
                    index_text=index_text,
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


def chunk_plaintext(
    text: str,
    doc_id: str,
    source: str,
    *,
    title: str | None = None,
    chunk_id_prefix: str | None = None,
    max_words: int = 320,
    overlap_words: int = 45,
) -> ParsedDocument:
    """Chunk plaintext, config, SQL, CSV/TSV, shell, or JSON files preserving line ranges."""
    doc_title = title or doc_id
    id_prefix = chunk_id_prefix or doc_id
    windows = _split_lines_with_ranges(
        text.splitlines(),
        start_line=1,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    chunks: list[Chunk] = []
    for idx, (s_line, e_line, content) in enumerate(windows):
        section = f"L{s_line}-{e_line}"
        heading_path = f"{source} ({section})"
        header_text = heading_path
        chunks.append(
            Chunk(
                chunk_id=f"{id_prefix}::l{s_line}-{e_line}::{idx}",
                doc_id=doc_id,
                section=section,
                heading_path=heading_path,
                source=source,
                chunk_index=idx,
                char_len=len(content),
                content=content,
                search_text=fold_accents(_split_identifiers(f"{header_text} {content}")),
                header_text=header_text,
                index_text=f"{header_text}\n\n{content}",
            )
        )
    return ParsedDocument(
        doc_id=doc_id,
        title=doc_title,
        frontmatter={},
        tags=[],
        char_len=len(text),
        chunks=chunks,
    )


def chunk_pages(
    pages: list[tuple[int, str]],
    doc_id: str,
    source: str,
    *,
    title: str | None = None,
    chunk_id_prefix: str | None = None,
    max_words: int = 320,
    overlap_words: int = 45,
) -> ParsedDocument:
    """Chunk extracted PDF pages (1-based page numbers), skipping empty/image-only pages."""
    doc_title = title or doc_id
    id_prefix = chunk_id_prefix or doc_id
    chunks: list[Chunk] = []
    total_chars = 0
    chunk_idx = 0

    for page_num, page_text in pages:
        cleaned = page_text.strip()
        if not cleaned:
            continue
        total_chars += len(cleaned)
        section = f"Page {page_num}"
        heading_path = f"{doc_title} > {section}"
        windows = _split_words_with_overlap(
            cleaned.split(), max_words=max_words, overlap_words=overlap_words
        )
        for part_idx, window_text in enumerate(windows):
            content = window_text.strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{id_prefix}::p{page_num}::{part_idx}",
                    doc_id=doc_id,
                    section=section,
                    heading_path=heading_path,
                    source=source,
                    chunk_index=chunk_idx,
                    char_len=len(content),
                    content=content,
                    search_text=fold_accents(_split_identifiers(f"{heading_path} {content}")),
                    header_text=heading_path,
                    index_text=f"{heading_path}\n\n{content}",
                )
            )
            chunk_idx += 1

    return ParsedDocument(
        doc_id=doc_id,
        title=doc_title,
        frontmatter={},
        tags=[],
        char_len=total_chars,
        chunks=chunks,
    )


def _match_code_symbol(line: str) -> str | None:
    match = _CODE_BOUNDARY_RE.match(line)
    if not match:
        return None
    for grp in match.groups():
        if grp:
            return grp
    return None


def chunk_code(
    text: str,
    doc_id: str,
    source: str,
    *,
    title: str | None = None,
    chunk_id_prefix: str | None = None,
    max_words: int = 280,
    overlap_words: int = 40,
) -> ParsedDocument:
    """Chunk source code along top-level symbol boundaries with 1-based line ranges."""
    doc_title = title or doc_id
    id_prefix = chunk_id_prefix or doc_id
    lines = text.splitlines()
    if not lines or not text.strip():
        return ParsedDocument(
            doc_id=doc_id,
            title=doc_title,
            frontmatter={},
            tags=[],
            char_len=len(text),
            chunks=[],
        )

    blocks: list[tuple[str, int, list[str]]] = []
    current_symbol = "module"
    current_start = 1
    current_lines: list[str] = []

    for idx, line in enumerate(lines, start=1):
        symbol = _match_code_symbol(line)
        if symbol is not None:
            if "\n".join(current_lines).strip():
                blocks.append((current_symbol, current_start, current_lines))
            current_symbol = symbol
            current_start = idx
            current_lines = [line]
        else:
            current_lines.append(line)

    if "\n".join(current_lines).strip():
        blocks.append((current_symbol, current_start, current_lines))

    chunks: list[Chunk] = []
    seen_slugs: dict[str, int] = {}
    chunk_idx = 0

    for symbol, block_start, block_lines in blocks:
        windows = _split_lines_with_ranges(
            block_lines,
            start_line=block_start,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        base_slug = slugify(symbol)
        occ = seen_slugs.get(base_slug, 0) + 1
        seen_slugs[base_slug] = occ
        sym_slug = base_slug if occ == 1 else f"{base_slug}-{occ}"
        for part_idx, (s_line, e_line, content) in enumerate(windows):
            heading_path = f"{source} > {symbol} (L{s_line}-L{e_line})"
            header_text = f"{symbol} {heading_path}"
            chunks.append(
                Chunk(
                    chunk_id=f"{id_prefix}::{sym_slug}::{part_idx}",
                    doc_id=doc_id,
                    section=symbol,
                    heading_path=heading_path,
                    source=source,
                    chunk_index=chunk_idx,
                    char_len=len(content),
                    content=content,
                    search_text=fold_accents(_split_identifiers(f"{header_text} {content}")),
                    header_text=header_text,
                    index_text=f"{header_text}\n\n{content}",
                )
            )
            chunk_idx += 1

    return ParsedDocument(
        doc_id=doc_id,
        title=doc_title,
        frontmatter={},
        tags=[],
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
