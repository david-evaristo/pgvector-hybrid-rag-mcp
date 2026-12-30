# CLAUDE.md

This file provides guidance to coding agents working in `pgvector-hybrid-rag-mcp`.

## Commands

```bash
# Setup (core + dev + optional PDF & LlamaIndex benchmark comparison)
uv sync --extra dev --extra pdf --extra benchmark

# Persistent PostgreSQL + pgvector container (port 5434, named volume, Podman/Docker)
uv run pgvector-rag db up
uv run pgvector-rag db status
uv run pgvector-rag db psql -- -c "\dt"
uv run pgvector-rag db down

# CLI operations
uv run pgvector-rag collections
uv run pgvector-rag status
uv run pgvector-rag ingest --collection <name> --dry-run
uv run pgvector-rag ingest --collection <name>
uv run pgvector-rag search "your query" --collection <name>
uv run pgvector-rag explain "your query" --collection <name>

# Run MCP server (stdio default / streamable-http with GET /health)
uv run pgvector-hybrid-rag-mcp
uv run pgvector-hybrid-rag-mcp --transport streamable-http --host 127.0.0.1 --port 8765

# Quality checks & unit tests (offline — no DB required)
uv run ruff check .
uv run mypy src
uv run bandit -r src
uv run pytest -v
uv run pytest --cov=pgvector_hybrid_rag_mcp

# Integration tests + 5-stage benchmark (ephemeral --rm DB on port 5433)
uv run pgvector-rag db up --bench
RAG_PGPORT=5433 uv run pytest -m integration -v
RAG_PGPORT=5433 uv run pgvector-rag bench
uv run pgvector-rag db down --bench

# Build & isolated uvx smoke test
uv build
uvx --from . pgvector-hybrid-rag-mcp --help
uvx --from . pgvector-rag --help
```

## Architecture

### Entrypoints

| File | Purpose |
|---|---|
| `src/pgvector_hybrid_rag_mcp/server.py` | FastMCP server (`pgvector-hybrid-rag-mcp`) — `stdio` (default) and `streamable-http` with `GET /health` |
| `src/pgvector_hybrid_rag_mcp/cli.py` | CLI (`pgvector-rag`) — `db` (`up`/`down`/`status`/`psql`), `ingest`, `search`, `status`, `collections`, `explain`, `bench` |

### Layer Overview

```
FastMCP tools (server.py / tools.py)  &  CLI (cli.py)
    └─ Core (core/ingestor.py, core/retrieval.py, core/chunker.py, core/embeddings.py, core/rrf.py)
        └─ Security (security.py)  ← root containment, symlink checks, secret blocking
        └─ DB (db/connection.py, db/schema.py, db/repository.py)  ← psycopg3 + pgvector HNSW + GIN
```

- **`config.py`** — `Settings(BaseSettings)` (`RAG_*` env vars) and `load_collections()` reading `~/.config/pgvector-hybrid-rag-mcp/collections.toml` (outside Git).
- **`security.py`** — Fail-closed path containment (`resolve_within_root`), recursive directory glob exclusion (`should_exclude`), and secret filename blocking (`is_sensitive_path`).
- **`db/schema.py`** — Idempotent DDL for `collections`, `documents`, `chunks` + `GIN(tsv)`, `GIN(search_text gin_trgm_ops)`, `HNSW(embedding vector_cosine_ops)`, `GIN(tags)`, `GIN(frontmatter jsonb_path_ops)`. Rejects model/dim/FTS mismatch without `--rebuild`.
- **`core/extractors.py`** — Fail-closed multi-format document extraction (Markdown, plaintext/configs, source code, optional lazy `pypdf` PDFs) and bounded binary-safe `read_document_text()`.
- **`core/chunker.py`** — Tolerant YAML frontmatter parser, hierarchical `heading_path` (`H1 > H2 > H3 > H4`), duplicate heading disambiguation (`seen_slugs`), sliding-window overlap, and Unicode accent folding.
- **`db/container.py`** — CLI-only Podman/Docker container lifecycle (`up`/`down`/`status`/`psql`, ephemeral `--bench` mode, `POSTGRES_PASSWORD` passed via `env`, never exposed as an MCP tool).
- **`core/embeddings.py`** — Lazy `ModelRegistry` wrapping `fastembed` ONNX (`paraphrase-multilingual-MiniLM-L12-v2` + `bge-reranker-v2-m3-int8`); MCP startup loads zero models.
- **`core/ingestor.py`** — Incremental SHA-256 diff planner and resumable batch ingestor (`--batch-size 24`).
- **`core/retrieval.py`** — GIN-indexed FTS first with automatic `pg_trgm` fallback when `hits < limit`, `pgvector HNSW` search (optional `hnsw.iterative_scan`), deterministic `RRF (k=60)`, optional cross-encoder reranking, and rollback-safe `EXPLAIN (ANALYZE, BUFFERS)`.
- **`benchmark/`** — Optional 5-stage evaluation runner and `LlamaIndex` `PGVectorStore` comparative variant (`[benchmark]` extra).

### Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `RAG_PGHOST` | `127.0.0.1` | PostgreSQL host |
| `RAG_PGPORT` | `5434` | PostgreSQL port (`5433` for ephemeral benchmark) |
| `RAG_PGDATABASE` | `rag_mcp` | Database name |
| `RAG_PGUSER` | `rag_mcp` | Database user |
| `RAG_PGPASSWORD` | `rag_mcp_local_only` | Database password |
| `RAG_PGIMAGE` | `docker.io/pgvector/pgvector:pg17` | PostgreSQL + `pgvector` container image |
| `RAG_PGCONTAINER` | `pgvector-hybrid-rag-db` | Persistent container name |
| `RAG_PGVOLUME` | `pgvector-hybrid-rag-data` | Persistent data volume name |
| `RAG_BENCH_CONTAINER` | `pgvector-hybrid-rag-bench` | Ephemeral benchmark container name |
| `RAG_BENCH_PORT` | `5433` | Ephemeral benchmark port |
| `RAG_CONTAINER_RUNTIME` | *(auto: podman → docker)* | Explicit container runtime (`podman` or `docker`) |
| `RAG_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | ONNX embedding model (384d) |
| `RAG_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3-int8` | Optional lazy ONNX reranker |
| `RAG_CACHE_DIR` | `~/.cache/pgvector-hybrid-rag-mcp/fastembed` | Local ONNX model cache |
| `RAG_COLLECTIONS_FILE` | `~/.config/pgvector-hybrid-rag-mcp/collections.toml` | External collection registry |
| `RAG_DEFAULT_COLLECTION` | *(auto if single)* | Default collection name |
| `RAG_BATCH_SIZE` | `24` | Files committed per ingest transaction |

## Security & Privacy Rules

- Never commit `.env`, `collections.toml`, or private vault paths/contents to Git.
- Always keep logging routed to `sys.stderr` so `stdio` JSON-RPC frames remain valid.
- Unit tests (`tests/`) must remain offline and fast; live DB tests belong under `@pytest.mark.integration`.
