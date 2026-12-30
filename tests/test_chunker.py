from pgvector_hybrid_rag_mcp.core.chunker import (
    _split_identifiers,
    chunk_code,
    chunk_markdown,
    chunk_pages,
    chunk_plaintext,
    fold_accents,
    normalize_tags,
    parse_frontmatter,
)


def test_fold_accents_portuguese():
    assert fold_accents("Configuração & Indexação Ágil") == "configuracao & indexacao agil"


def test_normalize_tags_list_and_string():
    assert normalize_tags(["#Python", "MCP", "python", "rag"]) == ["mcp", "python", "rag"]
    assert normalize_tags("#alpha, beta #gamma") == ["alpha", "beta", "gamma"]
    assert normalize_tags(None) == []


def test_parse_frontmatter_valid_and_date_conversion():
    raw = (
        "---\n"
        "title: Nota Técnica\n"
        "tags:\n"
        "  - pgvector\n"
        "  - RAG\n"
        "created: 2026-12-29\n"
        "---\n"
        "# Heading\n"
        "Body text.\n"
    )
    fm, body = parse_frontmatter(raw)
    assert fm["title"] == "Nota Técnica"
    assert fm["created"] == "2026-12-29"
    assert body.startswith("# Heading")


def test_parse_frontmatter_malformed_yaml_does_not_crash():
    raw = "---\ntitle: [unclosed\n---\n# Safe Heading\nContent stays intact.\n"
    fm, body = parse_frontmatter(raw, source="broken.md")
    assert fm == {}
    assert "# Safe Heading" in body
    assert "Content stays intact." in body


def test_chunk_markdown_heading_path_and_frontmatter():
    md = (
        "---\n"
        "title: Arquitetura\n"
        "tags: [mcp, postgres]\n"
        "---\n"
        "# Sistema\n"
        "Visão geral.\n"
        "## Busca\n"
        "Configuração híbrida.\n"
        "### Rerank\n"
        "Cross-encoder leve.\n"
        "## Ingestão\n"
        "Hash incremental.\n"
    )
    parsed = chunk_markdown(md, doc_id="arq", source="01-Projects/arq.md", chunk_id_prefix="c::arq")
    assert parsed.title == "Arquitetura"
    assert parsed.tags == ["mcp", "postgres"]
    paths = [c.heading_path for c in parsed.chunks]
    assert paths == [
        "Sistema",
        "Sistema > Busca",
        "Sistema > Busca > Rerank",
        "Sistema > Ingestão",
    ]
    assert parsed.chunks[1].search_text.startswith("sistema > busca configuracao hibrida")
    assert parsed.chunks[0].chunk_id == "c::arq::sistema::0"


def test_chunk_markdown_sliding_window_overlap():
    words = [f"word{i}" for i in range(50)]
    text = "# Big\n" + " ".join(words)
    parsed = chunk_markdown(
        text,
        doc_id="big",
        source="big.md",
        max_words=20,
        overlap_words=5,
        strip_frontmatter=False,
    )
    assert len(parsed.chunks) == 3
    first_tail = parsed.chunks[0].content.split()[-5:]
    second_head = parsed.chunks[1].content.split()[:5]
    assert first_tail == second_head


def test_chunk_markdown_duplicate_headings_get_unique_chunk_ids():
    md = (
        "# Part A\n"
        "## Artefatos\n"
        "First artifacts block.\n"
        "# Part B\n"
        "## Artefatos\n"
        "Second artifacts block.\n"
        "# Part C\n"
        "## Artefatos\n"
        "Third artifacts block.\n"
    )
    parsed = chunk_markdown(md, doc_id="dup", source="dup.md", strip_frontmatter=False)
    ids = [c.chunk_id for c in parsed.chunks]
    assert ids == [
        "dup::artefatos::0",
        "dup::artefatos-2::0",
        "dup::artefatos-3::0",
    ]


def test_split_identifiers_preserves_original_and_adds_tokens():
    assert _split_identifiers("resolveWithinRoot") == "resolveWithinRoot resolve within root"
    assert (
        _split_identifiers("credit_card_account_id")
        == "credit_card_account_id credit card account id"
    )
    assert _split_identifiers("HTTPServer") == "HTTPServer http server"
    assert (
        _split_identifiers("_build_filter_clause")
        == "_build_filter_clause build filter clause"
    )
    assert _split_identifiers("_privateCamel") == "_privateCamel private camel"
    assert _split_identifiers("___") == "___"
    assert _split_identifiers("plain words here") == "plain words here"


def test_chunk_markdown_ignores_hashes_inside_code_fences_and_supports_h4():
    md = (
        "# Real Title\n"
        "Intro text.\n"
        "```bash\n"
        "# this is a bash comment not a heading\n"
        "echo ok\n"
        "```\n"
        "~~~python\n"
        "# python comment inside tilde fence\n"
        "x = 1\n"
        "~~~\n"
        "#### Deep Detail\n"
        "Nested detail text.\n"
    )
    parsed = chunk_markdown(md, doc_id="fence", source="fence.md", strip_frontmatter=False)
    assert parsed.title == "Real Title"
    paths = [c.heading_path for c in parsed.chunks]
    assert paths == ["Real Title", "Real Title > Deep Detail"]
    assert "# this is a bash comment" in parsed.chunks[0].content


def test_chunk_markdown_inline_triple_backticks_do_not_swallow_headings():
    md = (
        "# Start\n"
        "```inline``` trailing text on same line\n"
        "## Real Heading\n"
        "Body after inline code.\n"
    )
    parsed = chunk_markdown(md, doc_id="inline", source="inline.md", strip_frontmatter=False)
    assert [c.heading_path for c in parsed.chunks] == ["Start", "Start > Real Heading"]


def test_chunk_markdown_header_text_includes_frontmatter_metadata_on_first_chunk():
    md = (
        "---\n"
        "title: Guia RAG\n"
        "summary: Arquitetura híbrida com pgvector\n"
        "description: Detalhes de indexação\n"
        "aliases:\n"
        "  - rag-guide\n"
        "  - busca-hibrida\n"
        "---\n"
        "# Visão Geral\n"
        "Corpo do texto com credit_card_account_id.\n"
        "## Detalhes\n"
        "Segundo bloco.\n"
    )
    parsed = chunk_markdown(md, doc_id="guia", source="guia.md")
    first, second = parsed.chunks
    assert "Guia RAG" in first.header_text
    assert "Arquitetura híbrida com pgvector" in first.header_text
    assert "Detalhes de indexação" in first.header_text
    assert "rag-guide" in first.header_text
    assert "busca-hibrida" in first.header_text
    # Second chunk keeps heading/title but does not repeat summary/aliases
    assert "Arquitetura híbrida com pgvector" not in second.header_text
    # Body content stays clean while search_text includes split identifier tokens
    assert "credit card account id" not in first.content
    assert "credit card account id" in first.search_text
    assert first.index_text.startswith(first.header_text)


def test_chunk_plaintext_line_ranges_and_empty_text():
    empty = chunk_plaintext("   \n\n  ", doc_id="empty", source="empty.txt")
    assert empty.chunks == []

    lines = [f"key_{i} = 'value {i}'" for i in range(60)]
    text = "\n".join(lines)
    parsed = chunk_plaintext(
        text, doc_id="cfg", source="config.toml", max_words=60, overlap_words=10
    )
    assert len(parsed.chunks) >= 2
    assert parsed.chunks[0].heading_path.startswith("config.toml (L1-")
    assert "key_0" in parsed.chunks[0].content


def test_chunk_pages_skips_blank_pages():
    pages = [(1, "First page content."), (2, "   \n  "), (3, "Third page content.")]
    parsed = chunk_pages(pages, doc_id="doc", source="files/doc.pdf", title="My PDF")
    assert [c.section for c in parsed.chunks] == ["Page 1", "Page 3"]
    assert [c.heading_path for c in parsed.chunks] == ["My PDF > Page 1", "My PDF > Page 3"]


def test_chunk_code_python_and_ts_boundaries_with_line_ranges():
    py_src = (
        "import os\n\n"
        "class DataLoader:\n"
        "    def load(self):\n"
        "        return []\n\n"
        "async def resolveWithinRoot(path):\n"
        "    return path\n"
    )
    py_doc = chunk_code(py_src, doc_id="loader", source="src/loader.py")
    assert any("DataLoader" in c.heading_path for c in py_doc.chunks)
    assert any("resolveWithinRoot" in c.heading_path for c in py_doc.chunks)
    fn_chunk = next(c for c in py_doc.chunks if "resolveWithinRoot" in c.heading_path)
    assert "(L" in fn_chunk.heading_path
    assert "resolve within root" in fn_chunk.search_text

    ts_src = (
        "export interface SearchOptions {\n"
        "  topK: number;\n"
        "}\n\n"
        "export const fetchResults = async (q: string) => {\n"
        "  return q;\n"
        "};\n"
    )
    ts_doc = chunk_code(ts_src, doc_id="search", source="web/search.ts")
    assert any("SearchOptions" in c.heading_path for c in ts_doc.chunks)
    assert any("fetchResults" in c.heading_path for c in ts_doc.chunks)
