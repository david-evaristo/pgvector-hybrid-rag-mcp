import json
import re
from collections import Counter
from pathlib import Path

from pgvector_hybrid_rag_mcp.core.chunker import load_corpus

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
GOLDEN_PATH = ROOT / "data" / "golden_queries.jsonl"

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"/home/zaycol"),
]


def test_corpus_chunk_count_within_spec():
    chunks = load_corpus(CORPUS_DIR)
    assert 60 <= len(chunks) <= 100, f"Expected 60-100 chunks, got {len(chunks)}"
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk IDs found"


def test_golden_dataset_has_30_stratified_valid_queries():
    chunks = load_corpus(CORPUS_DIR)
    valid_ids = {c.chunk_id for c in chunks}

    rows = [json.loads(line) for line in GOLDEN_PATH.read_text().splitlines() if line.strip()]
    assert len(rows) == 30

    counts = Counter(row["category"] for row in rows)
    assert counts == {"lexical": 10, "semantic": 10, "ambiguous": 10}

    for row in rows:
        assert row["relevant_chunk_ids"], f"Query {row['query_id']} has no relevant chunk IDs"
        for cid in row["relevant_chunk_ids"]:
            assert cid in valid_ids, f"Query {row['query_id']} references unknown chunk {cid}"


def test_zero_secrets_or_personal_paths():
    for md_file in sorted(CORPUS_DIR.glob("*.md")):
        content = md_file.read_text()
        for pat in SECRET_PATTERNS:
            assert not pat.search(content), f"Matched forbidden pattern {pat.pattern} in {md_file}"

    golden_text = GOLDEN_PATH.read_text()
    for pat in SECRET_PATTERNS:
        assert not pat.search(golden_text), f"Matched forbidden pattern {pat.pattern} in golden"
