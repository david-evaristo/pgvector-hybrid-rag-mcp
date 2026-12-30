import sys
from pathlib import Path

import pytest

from pgvector_hybrid_rag_mcp.core.extractors import (
    extract_document,
    extract_pdf_pages,
    is_binary_bytes,
    read_document_text,
)


def test_is_binary_bytes():
    assert is_binary_bytes(b"hello world\n") is False
    assert is_binary_bytes(b"abc\x00def") is True


def test_extract_document_dispatches_supported_and_skips_unsupported_or_binary(tmp_path: Path):
    md_file = tmp_path / "note.md"
    md_file.write_text("---\ntitle: Note\n---\n# H1\nBody text.", encoding="utf-8")
    md_doc = extract_document(md_file, "note.md", "demo")
    assert md_doc is not None
    assert md_doc.title == "Note"
    assert len(md_doc.chunks) == 1

    py_file = tmp_path / "mod.py"
    py_file.write_text("def hello_world():\n    return 'ok'\n", encoding="utf-8")
    py_doc = extract_document(py_file, "mod.py", "demo")
    assert py_doc is not None
    assert any("hello_world" in c.heading_path for c in py_doc.chunks)

    toml_file = tmp_path / "cfg.toml"
    toml_file.write_text('[section]\nkey = "value"\n', encoding="utf-8")
    toml_doc = extract_document(toml_file, "cfg.toml", "demo")
    assert toml_doc is not None
    assert len(toml_doc.chunks) == 1

    json_file = tmp_path / "data.json"
    json_file.write_text('{"item": "cafe"}', encoding="utf-8")
    json_doc = extract_document(json_file, "data.json", "demo")
    assert json_doc is not None
    assert len(json_doc.chunks) == 1

    bin_file = tmp_path / "fake.txt"
    bin_file.write_bytes(b"text\x00binary")
    assert extract_document(bin_file, "fake.txt", "demo") is None

    unsupported = tmp_path / "image.png"
    unsupported.write_bytes(b"\x89PNG\r\n")
    assert extract_document(unsupported, "image.png", "demo") is None


def test_extract_pdf_pages_handles_blank_and_corrupted_pdf(tmp_path: Path):
    pypdf = pytest.importorskip("pypdf")
    blank_pdf = tmp_path / "blank.pdf"
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with blank_pdf.open("wb") as fh:
        writer.write(fh)

    assert extract_pdf_pages(blank_pdf) == []
    parsed = extract_document(blank_pdf, "blank.pdf", "demo")
    assert parsed is not None
    assert parsed.chunks == []

    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"not a real pdf")
    assert extract_pdf_pages(bad_pdf) == []


def test_extract_pdf_pages_strips_nul_bytes(tmp_path: Path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")

    class _FakePage:
        def extract_text(self) -> str:
            return "Hello\x00World\x00"

    class _FakeReader:
        is_encrypted = False
        pages = [_FakePage()]

        def __init__(self, _path: str) -> None:
            pass

    monkeypatch.setattr(pypdf, "PdfReader", _FakeReader)
    pdf = tmp_path / "nul.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    assert extract_pdf_pages(pdf) == [(1, "HelloWorld")]


def test_extract_pdf_pages_raises_helpful_error_when_pypdf_missing(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    with pytest.raises(RuntimeError, match="uv sync --extra pdf"):
        extract_pdf_pages(pdf)


def test_read_document_text_handles_md_code_and_rejects_binary(tmp_path: Path):
    md = tmp_path / "a.md"
    md.write_text("---\ntitle: Doc A\n---\n# Title\nBody.", encoding="utf-8")
    title, fm, body = read_document_text(md, "a.md")
    assert title == "Doc A"
    assert fm["title"] == "Doc A"
    assert body.startswith("# Title")

    py = tmp_path / "b.py"
    py.write_text("def foo():\n    return 1\n", encoding="utf-8")
    title, fm, body = read_document_text(py, "b.py")
    assert title == "b"
    assert fm == {}
    assert "def foo()" in body

    binary = tmp_path / "c.txt"
    binary.write_bytes(b"a\x00b")
    with pytest.raises(ValueError, match="binary"):
        read_document_text(binary, "c.txt")

    unsupported = tmp_path / "d.png"
    unsupported.write_bytes(b"\x89PNG\r\n")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        read_document_text(unsupported, "d.png")

    large = tmp_path / "large.txt"
    large.write_text("x" * 2048, encoding="utf-8")
    with pytest.raises(ValueError, match="max_file_bytes"):
        read_document_text(large, "large.txt", max_file_bytes=1024)
