# pgvector-hybrid-rag-mcp

Persistent, incremental, multilingual (**PT-BR / EN**) hybrid RAG **MCP server** and **CLI** backed by **PostgreSQL + `pgvector` (`HNSW`)**, `tsvector` + `unaccent` + `pg_trgm`, deterministic **Reciprocal Rank Fusion (`RRF`, `k=60`)**, and optional lazy-loaded **CPU ONNX cross-encoder reranking** (zero PyTorch, zero API keys).

Built to run comfortably on constrained laptops (**8 GB RAM / mechanical HDD / no CUDA**) using rootless **Podman** (no daemon on boot) while delivering reproducible evaluation metrics (`Recall@5`, `MRR@5`, `nDCG@5`, `EXPLAIN (ANALYZE, BUFFERS)`, and an optional `LlamaIndex` comparison).

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Local Markdown Collections (outside Git)"]
        DOCS["Obsidian Vaults / Docs\n(PT-BR / EN)"]
    end

    subgraph Ingest["Incremental Ingest"]
        SCAN["SHA-256 Scanner +\nSecret Guard"]
        CHUNK["Frontmatter YAML +\nheading_path + overlap"]
        EMB["fastembed CPU ONNX\n(lazy-loaded, 384d)"]
    end

    subgraph PG["Podman Rootless — PostgreSQL 17 (127.0.0.1:5434)"]
        T_DOCS["documents\n(sha256, tags GIN, frontmatter JSONB)"]
        T_CHUNKS["chunks\n(tsv GIN + search_text pg_trgm + HNSW)"]
    end

    subgraph Search["Hybrid Retrieval"]
        LEX["Lexical: tsvector + unaccent + pg_trgm"]
        VEC["Vector: pgvector HNSW (cosine)"]
        RRF["RRF k=60 + Metadata Filters"]
        RR["Cross-Encoder ONNX\n(optional, rerank=True)"]
    end

    subgraph API["Interfaces"]
        MCP["FastMCP Server (stdio / HTTP)\n6 typed tools"]
        CLI["CLI: pgvector-rag\ningest · search · status · explain · bench"]
    end

    DOCS --> SCAN --> CHUNK --> EMB --> T_CHUNKS
    CHUNK --> T_DOCS
    T_CHUNKS --> LEX --> RRF
    T_CHUNKS --> VEC --> RRF
    T_DOCS --> RRF
    RRF --> RR
    RRF --> MCP
    RR --> MCP
    RRF --> CLI
    RR --> CLI
```

## Key Features

- **Persistent & incremental ingestion:** tracks `sha256` per file, skips unchanged notes, deletes stale rows via `ON DELETE CASCADE`, and commits in resumable batches (`--batch-size 24`). Supports `--dry-run` and `--rebuild`.
- **Multilingual PT-BR / EN by default:** uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dims, 220 MB ONNX) + per-collection PostgreSQL `fts_config` (`portuguese`, `english`, `simple`, `spanish`) with `unaccent` and accent-folded `pg_trgm`.
- **Optional lazy reranking:** `rerank=False` by default for fast RRF retrieval (~25 ms SQL); `rerank=True` lazy-loads `BAAI/bge-reranker-v2-m3-int8` (570 MB INT8) on demand.
- **Fail-closed security:**
  - Private collection configs live outside Git (`~/.config/pgvector-hybrid-rag-mcp/collections.toml`).
  - `rag_ingest` only accepts pre-configured collection names (never arbitrary filesystem paths).
  - `rag_get_document` enforces symlink-safe root containment and blocks `.env`, `.pem`, `.key`, `id_rsa*`, `*secret*`, and `*credential*`.
  - Model/dimension/FTS mismatch raises an explicit error unless `--rebuild` is passed.
- **DBA observability:** built-in `rag_explain` / `pgvector-rag explain` runs `EXPLAIN (ANALYZE, BUFFERS)` inside a rollback-safe transaction.
- **Zero-secret public benchmark:** compares Lexical, Vector `HNSW`, Hybrid `RRF`, `RRF + Cross-Encoder`, and optional `LlamaIndex` `PGVectorStore` on a self-contained corpus (`corpus/` + `data/golden_queries.jsonl`).

## Quick Start

### 1. Install

```bash
uv sync
# Optional dev tools and LlamaIndex comparison benchmark:
uv sync --extra dev --extra benchmark
```

### 2. Start PostgreSQL + `pgvector` (rootless Podman)

```bash
# Persistent daily-use database (port 5434, named volume pgvector-hybrid-rag-data)
./scripts/pgvector-db.sh start
./scripts/pgvector-db.sh status
```

### 3. Configure a local collection (outside Git)

Create `~/.config/pgvector-hybrid-rag-mcp/collections.toml`:

```toml
default_collection = "my-notes"

[collections.my-notes]
path = "/absolute/path/to/your/markdown/vault"
fts_config = "portuguese"
exclude_globs = [".obsidian/**", ".trash/**", ".git/**", "07-Exports/**"]
max_file_bytes = 524288
```

### 4. Ingest & Search via CLI

```bash
uv run pgvector-rag ingest --collection my-notes --dry-run
uv run pgvector-rag ingest --collection my-notes
uv run pgvector-rag search "como configurar busca híbrida" --collection my-notes
uv run pgvector-rag search "como configurar busca híbrida" --collection my-notes --rerank
uv run pgvector-rag status --collection my-notes
uv run pgvector-rag explain "como configurar busca híbrida" --collection my-notes
```

## MCP Server Configuration

Add to your MCP client configuration (Antigravity, Claude Code, etc.):

```json
{
  "mcpServers": {
    "pgvector-hybrid-rag": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/pgvector-hybrid-rag-mcp",
        "run",
        "pgvector-hybrid-rag-mcp"
      ]
    }
  }
}
```

### Exposed MCP Tools

| Tool | Description |
|------|-------------|
| `rag_search` | Hybrid `RRF` (default), `vector`, or `lexical` search with `folder`, `exclude_folders`, `tags`, `frontmatter`, and optional `rerank`. |
| `rag_get_document` | Safely read a Markdown note inside its configured collection root (with truncation guard). |
| `rag_list_collections` | List configured collections and live PostgreSQL document/chunk counts (zero ONNX loaded). |
| `rag_status` | PostgreSQL/`pgvector` health, relation sizes (`HNSW`, `GIN`), and collection stats. |
| `rag_ingest` | Incremental SHA-256 sync for pre-configured collections only (`dry_run` supported). |
| `rag_explain` | Rollback-safe `EXPLAIN (ANALYZE, BUFFERS)` for vector (`HNSW`) or lexical queries. |

## Tests & Reproducible Benchmark

```bash
# Lint, type checks, and unit tests (no DB required)
uv run ruff check .
uv run mypy src
uv run pytest -v

# Integration tests + 5-stage benchmark on isolated ephemeral DB (port 5433)
./scripts/pgvector-db.sh bench-start
RAG_PGPORT=5433 uv run pytest -m integration -v
RAG_PGPORT=5433 uv run pgvector-rag bench
./scripts/pgvector-db.sh bench-stop
```

## Benchmark Results (Public Corpus — 72 chunks / 30 queries)

| Stage | Recall@5 | MRR@5 | nDCG@5 | SQL p50/p95 (ms) | Rerank p50/p95 (ms) | Total p50/p95 (ms) |
|-------|----------|-------|--------|------------------|---------------------|--------------------|
| 1. Lexical (`tsvector` + `unaccent` + `pg_trgm`) | 0.967 | 0.917 | 0.918 | 22.13 / 26.53 | 0.00 / 0.00 | 22.13 / 26.53 |
| 2a. Vector HNSW (`ef_search=40`) | 0.983 | 0.950 | 0.948 | 3.40 / 3.60 | 0.00 / 0.00 | 3.40 / 3.60 |
| 2b. Vector HNSW (`ef_search=100`) | 0.983 | 0.950 | 0.948 | 3.47 / 3.73 | 0.00 / 0.00 | 3.47 / 3.73 |
| 3. Hybrid RRF (`k=60`, top-20) | 0.983 | **1.000** | 0.982 | 26.03 / 31.03 | 0.00 / 0.00 | 26.03 / 31.03 |
| 4. Hybrid RRF + Cross-Encoder | **1.000** | **1.000** | **0.995** | 29.39 / 40.38 | 394.27 / 561.18 | 431.20 / 582.91 |
| 5. LlamaIndex Hybrid + Cross-Encoder | **1.000** | 0.983 | 0.987 | 19.73 / 28.04 | 319.06 / 453.96 | 336.09 / 477.85 |

See [`results/BENCHMARK.md`](results/BENCHMARK.md) for the full measured report, category breakdown, index sizes, and `EXPLAIN (ANALYZE, BUFFERS)` plans.

## Privacy & Security

No private vault paths, note contents, credentials, or `.env` files are stored in this repository. All collection paths live in `~/.config/pgvector-hybrid-rag-mcp/collections.toml` (or local `.env`, git-ignored).

## License

MIT
