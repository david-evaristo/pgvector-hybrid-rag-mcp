from pgvector_hybrid_rag_mcp.core.chunker import (
    chunk_markdown,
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
