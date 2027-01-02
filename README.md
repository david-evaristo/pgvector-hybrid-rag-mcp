<div align="center">

<img src="https://raw.githubusercontent.com/david-evaristo/pgvector-hybrid-rag-mcp/main/docs/assets/logo-96.png" alt="pgvector-hybrid-rag-mcp logo" width="96" height="96" />

# pgvector Hybrid RAG MCP Server

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastMCP](https://img.shields.io/badge/FastMCP-4.2+-00ADD8.svg)](https://github.com/jlowin/fastmcp)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![PyPI version](https://img.shields.io/pypi/v/pgvector-hybrid-rag-mcp.svg?color=blue)](https://pypi.org/project/pgvector-hybrid-rag-mcp/)
[![GitHub release](https://img.shields.io/github/v/release/david-evaristo/pgvector-hybrid-rag-mcp?include_prereleases&color=orange)](https://github.com/david-evaristo/pgvector-hybrid-rag-mcp/releases)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![M8ven Score](https://m8ven.ai/badge/mcp/david-evaristo/pgvector-hybrid-rag-mcp)](https://m8ven.ai/mcp/david-evaristo/pgvector-hybrid-rag-mcp?s=readme)

**A persistent, incremental, multilingual (PT-BR/EN) hybrid RAG MCP server and CLI backed by PostgreSQL + `pgvector` (`HNSW`), `tsvector`/`unaccent` + `pg_trgm`, `RRF`, and lazy CPU ONNX reranking.**

[Features](#-key-features) • [Architecture](#-architecture) • [Quickstart](#-quickstart) • [Tools & CLI](#-tools--cli) • [Benchmark](#-benchmark--scale-results) • [Security](#-security-architecture) • [Configuration](#-configuration) • [Development](#-development--contributing) • [Privacy](PRIVACY.md) • [License](#-license)

</div>

---

## ⚡ Overview

**pgvector-hybrid-rag-mcp** connects AI coding assistants and LLMs (such as **Claude Desktop**, **Claude Code**, **Cursor**, and **Antigravity**) to your local Markdown vaults, configuration files, PDFs, and active source-code repositories using the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/).

Engineered to run comfortably on constrained laptops (**8 GB RAM / mechanical HDD / no CUDA**) with rootless **Podman** and **CPU ONNX (`fastembed`)**, it combines production-grade database retrieval patterns — persistent `HNSW` vector indexing, GIN full-text search with automatic `pg_trgm` fallback, deterministic Reciprocal Rank Fusion (`RRF`), optional INT8 cross-encoder reranking, and rollback-safe `EXPLAIN (ANALYZE, BUFFERS)` — with zero PyTorch and zero API keys required.

---

## ✨ Key Features

- 🔄 **Persistent & Incremental Ingestion**: Tracks `sha256` per file, skips unchanged notes in under half a second on 2,000+ documents, cascades deletes automatically, and commits in resumable batches (`--batch-size 24`).
- 🌍 **Multilingual PT-BR / EN Out of the Box**: Defaults to `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dims, CPU ONNX) paired with per-collection `fts_config` (`portuguese`, `english`, `simple`, `spanish`), `unaccent`, and accent-folded `pg_trgm`.
- ⚡ **Sub-25 ms Hybrid Search at 31k+ Chunks**: Runs weighted GIN-indexed `tsvector` FTS (`setweight A/B` + `snake_case`/`camelCase` identifier splitting) with automatic `pg_trgm` fallback when `hits < limit`, fused deterministically with `pgvector` `HNSW` via `RRF (k=60)`.
- 📄 **Multi-Format & Code Aware (`v0.2.0`)**: Per-collection `include_extensions` supports Markdown (`H1–H4`, code-fence aware), plaintext/configs (`.toml`, `.yaml`, `.json`, `.sql`, `.sh`, `.csv`, `.tsv`, `.base`), optional PDF extraction (`[pdf]` extra via `pypdf`, zero OCR/PyTorch), and line-ranged symbol chunking for `.py`/`.ts`/`.tsx`/`.js`/`.jsx`/`.go`/`.rs`.
- 🌐 **Multi-Collection Search & Sync**: Query one collection, an explicit list (`collections=[...]`), or every configured collection (`collection="all"`), and sync everything via `rag_ingest(collection="all")` or `pgvector-rag ingest --all`.
- 🎯 **Optional Lazy Cross-Encoder Reranking**: `rerank=False` by default keeps startup instant and RAM low; `rerank=True` lazy-loads `BAAI/bge-reranker-v2-m3-int8` on demand.
- 🗂️ **Obsidian & Metadata Aware**: Tolerant YAML frontmatter parsing, hierarchical `heading_path` (`H1 > H2 > H3 > H4`), duplicate heading disambiguation, and parameterized filters (`folder`, `exclude_folders`, `tags`, `frontmatter`).
- 🔍 **Built-in DBA Observability**: `rag_explain` / `pgvector-rag explain` executes `EXPLAIN (ANALYZE, BUFFERS)` safely inside a rolled-back transaction.
- 🌐 **Dual Transport & Health Route**: Supports `stdio` (default for `uvx`) and `streamable-http` with a built-in `GET /health` endpoint and logging routed strictly to `stderr`.

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Clients ["MCP Clients"]
        CD["Claude Desktop"]
        CC["Claude Code / Cursor / Antigravity"]
        CLI["Terminal (pgvector-rag CLI)"]
    end

    subgraph Server ["pgvector-hybrid-rag-mcp (FastMCP 4.2+)"]
        Transport["stdio (uvx) / streamable-http (+ /health)"]
        Sec["Security Guard\n(root containment + secret block)"]
        Ingest["Incremental SHA-256 Ingestor\n(frontmatter + heading_path)"]
        Models["Lazy ONNX Registry\n(fastembed, no PyTorch)"]
        Search["Hybrid Search + RRF (k=60)\n+ Optional Rerank"]
        Transport --> Sec --> Ingest & Search
        Ingest --> Models
        Search --> Models
    end

    subgraph Target ["Local Storage & DB"]
        Vault["Markdown Collections\n(collections.toml outside Git)"]
        PG["PostgreSQL 17 + pgvector (Podman)\nHNSW + GIN tsv + pg_trgm + JSONB"]
    end

    Clients <-->|MCP / CLI| Transport
    Ingest --> Vault
    Ingest --> PG
    Search --> PG
```

---

## 🚀 Quickstart

### Prerequisites

- [uv / uvx](https://docs.astral.sh/uv/) installed (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- Python `>=3.12,<3.14` (automatically provisioned by `uvx`)
- Rootless [Podman](https://podman.io/) or Docker to run PostgreSQL 17 + `pgvector`

<details>
<summary><b>🗄️ Start PostgreSQL + pgvector & Configure a Collection</b></summary>

1. Start the persistent Podman/Docker container (port `5434`, named volume `pgvector-hybrid-rag-data`):

```bash
uvx --from pgvector-hybrid-rag-mcp pgvector-rag db up
uvx --from pgvector-hybrid-rag-mcp pgvector-rag db status
```

2. Create `~/.config/pgvector-hybrid-rag-mcp/collections.toml` (kept outside Git):

```toml
default_collection = "my-notes"

[collections.my-notes]
path = "/path/to/your/markdown/vault"
fts_config = "portuguese"
exclude_globs = [".obsidian/**", ".trash/**", ".git/**", "07-Exports/**"]
max_file_bytes = 524288
```

3. Run a dry-run preview and initial incremental ingest:

```bash
uvx --from pgvector-hybrid-rag-mcp pgvector-rag ingest --collection my-notes --dry-run
uvx --from pgvector-hybrid-rag-mcp pgvector-rag ingest --collection my-notes
```

</details>

---

### Configuration by Client

<details open>
<summary><b>Claude Desktop</b></summary>

Edit your `claude_desktop_config.json`:
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
- **Linux**: `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "pgvector-hybrid-rag": {
      "command": "uvx",
      "args": ["pgvector-hybrid-rag-mcp"],
      "env": {
        "RAG_PGHOST": "127.0.0.1",
        "RAG_PGPORT": "5434",
        "RAG_PGDATABASE": "rag_mcp",
        "RAG_PGUSER": "rag_mcp",
        "RAG_PGPASSWORD": "rag_mcp_local_only"
      }
    }
  }
}
```

</details>

<details>
<summary><b>Claude Code (CLI)</b></summary>

```bash
claude mcp add pgvector-hybrid-rag -s user \
  --env RAG_PGHOST=127.0.0.1 \
  --env RAG_PGPORT=5434 \
  --env RAG_PGDATABASE=rag_mcp \
  --env RAG_PGUSER=rag_mcp \
  --env RAG_PGPASSWORD=rag_mcp_local_only \
  -- uvx pgvector-hybrid-rag-mcp
```

</details>

<details>
<summary><b>Cursor & Other MCP Clients</b></summary>

In Cursor Settings > Features > MCP Servers:
- **Name**: `pgvector-hybrid-rag`
- **Type**: `command`
- **Command**: `uvx pgvector-hybrid-rag-mcp`
- Configure `RAG_*` variables via environment settings or a local `.env` file.

</details>

<details>
<summary><b>Streamable HTTP Mode (+ `/health`)</b></summary>

Start the server independently over loopback HTTP:

```bash
uvx pgvector-hybrid-rag-mcp --transport streamable-http --host 127.0.0.1 --port 8765
```

Verify readiness:

```bash
curl http://127.0.0.1:8765/health
```

</details>

---

## 🛠️ Tools & CLI

### MCP Tools (6)

| Tool | Parameters | Description |
|---|---|---|
| `rag_search` | `query: str, collection?: str, collections?: list[str], mode="hybrid", top_k=5, rerank=False, folder?: str, exclude_folders?: list[str], tags?: list[str], frontmatter?: dict, ef_search=40` | Runs `hybrid` (`RRF k=60`), `vector` (`HNSW`), or `lexical` (`weighted GIN FTS` + `pg_trgm` fallback) search across one, multiple, or all (`"all"`) collections. |
| `rag_get_document` | `rel_path: str, collection?: str, max_chars=12000` | Safely reads a document (Markdown, config/text, code, or PDF) inside its configured collection root with traversal/secret blocking and truncation. |
| `rag_list_collections` | — | Lists configured collections merged with live PostgreSQL document/chunk counts (zero ONNX loaded). |
| `rag_status` | `collection?: str` | Reports PostgreSQL/`pgvector` health, relation sizes (`HNSW`, `GIN`), and collection stats. |
| `rag_ingest` | `collection?: str, dry_run=False` | Incrementally syncs one or all (`"all"`) pre-configured collections using SHA-256 hashing (fail-closed against arbitrary paths). |
| `rag_explain` | `query: str, collection?: str, mode="vector", ef_search=40, force_index=False` | Runs rollback-safe `EXPLAIN (ANALYZE, BUFFERS)` for vector (`HNSW`) or lexical queries. |

### CLI (`pgvector-rag`)

| Subcommand | Description |
|---|---|
| `pgvector-rag db {up,down,status,psql} [--bench] [--runtime podman\|docker] [--json]` | Manage the local PostgreSQL + `pgvector` container (`start`/`stop` aliases, ephemeral `--bench` DB on `5433`, interactive or piped `psql`) |
| `pgvector-rag ingest [--collection NAME \| --all] [--dry-run] [--rebuild] [--batch-size N]` | Incremental SHA-256 sync with resumable batch commits across one or all collections |
| `pgvector-rag search "<query>" [--collection NAME\|all] [--collections A,B] [--mode hybrid\|vector\|lexical] [--rerank] [--folder F] [--tag T]` | Query collections from the terminal (`--json` supported) |
| `pgvector-rag collections [--json]` | List configured and indexed collections |
| `pgvector-rag status [--collection NAME] [--json]` | Inspect DB health, `pgvector` version, and index sizes |
| `pgvector-rag explain "<query>" [--mode vector\|lexical] [--ef-search N] [--force-index]` | Inspect live `EXPLAIN (ANALYZE, BUFFERS)` plan |
| `pgvector-rag bench [--skip-llamaindex] [--allow-remote]` | Run the 5-stage public comparative benchmark (isolated to loopback `port 5433` by default; ignores remote `RAG_PGDSN`) |

---

## 📊 Benchmark & Scale Results

### Public Reproducible Benchmark (72 chunks / 30 stratified queries, `v0.2.2`)

| Stage | Recall@5 | MRR@5 | nDCG@5 | SQL p50/p95 (ms) | Rerank p50/p95 (ms) | Total p50/p95 (ms) |
|---|---|---|---|---|---|---|
| 1. Lexical (`tsvector` + `unaccent` + `pg_trgm`) | 0.967 | 0.900 | 0.906 | 28.94 / 43.85 | 0.00 / 0.00 | 28.94 / 43.85 |
| 2a. Vector HNSW (`ef_search=40`) | 0.983 | 0.950 | 0.948 | 7.10 / 8.80 | 0.00 / 0.00 | 7.10 / 8.80 |
| 2b. Vector HNSW (`ef_search=100`) | 0.983 | 0.950 | 0.948 | 6.36 / 9.07 | 0.00 / 0.00 | 6.36 / 9.07 |
| 3. Hybrid RRF (`k=60`, top-20) | 0.983 | **1.000** | 0.982 | 35.80 / 64.42 | 0.00 / 0.00 | 35.80 / 64.42 |
| 4. Hybrid RRF + Cross-Encoder | **1.000** | **1.000** | **0.995** | 39.13 / 59.70 | 609.61 / 965.39 | 646.76 / 1023.86 |
| 5. LlamaIndex Hybrid + Cross-Encoder | **1.000** | 0.983 | 0.987 | 25.60 / 79.78 | 488.04 / 863.77 | 511.61 / 914.86 |

See [`results/BENCHMARK.md`](results/BENCHMARK.md) for category breakdowns, index sizes, and raw `EXPLAIN (ANALYZE, BUFFERS)` plans.

### Real-World Vault Scale

**Local CPU Baseline (2,037 docs / 31,128 chunks, PostgreSQL 17 + `pgvector 1.0.0`, loopback)**

- **Index footprint:** `idx_chunks_hnsw` `58 MB` | `idx_chunks_search_trgm` `45 MB` | `chunks` `44 MB` | `idx_chunks_tsv` `19 MB`
- **Incremental no-op rescan:** **`412.9 ms`** (`added=0, updated=0, unchanged=2037`)
- **Native `EXPLAIN (ANALYZE, BUFFERS)`:** `Index Scan using idx_chunks_hnsw` + `Memoize -> Index Only Scan (Heap Fetches: 0)` in **`1.886 ms`** (without `enable_seqscan = off`)
- **Live query latency:** `vector` **`14.37 ms`** | `lexical` **`23.21 ms`** | `hybrid` (`rerank=False`) **`23.22 ms`** | `hybrid` + `bge-reranker-v2-m3-int8` CPU rerank **`16.4 s`** (why `rerank=False` is the default)

**Cloud Serverless Scale (4,110 docs / 65,741 chunks, 6 collections, PostgreSQL 18.7 + `pgvector 0.8.7`, Neon `aws-sa-east-1`, TLS `verify-full`, 0 local DB RAM)**

- **Storage footprint:** `570 MB` total DB size (`idx_chunks_hnsw` `122 MB` | `chunks` `100 MB` | `idx_chunks_search_trgm` `65 MB` | `idx_chunks_tsv` `36 MB` | `documents` `1.9 MB`)
- **Warm `EXPLAIN (ANALYZE, BUFFERS)` (49,877-chunk single collection):** `Index Scan using idx_chunks_hnsw` + `Memoize -> Index Only Scan (Heap Fetches: 0)` in **`0.638 ms`** (`Planning Time: 0.976 ms`, zero disk reads)
- **Warm cross-collection latency (6 collections, over TLS `verify-full`):** `lexical` **`60.08 ms`** | `vector` **`128.53 ms`** | `hybrid` (`rerank=False`) **`239.46 ms`** *(note: queries with zero exact GIN FTS hits fall back to `pg_trgm` `word_similarity()` scans, which can take several seconds on ~50k chunks at 0.25 CU)*
- **Incremental rescan across all 6 collections (`--dry-run`):** **`15.65 s`** (`4,103` unchanged skipped via SHA-256)

---

## 🔒 Security Architecture

> [!IMPORTANT]
> This server is **local-first** and **fail-closed**. Private collection configs, vault contents, and credentials never belong inside the repository.

1. **External Collection Registry**: `rag_ingest` only accepts collection names declared in `~/.config/pgvector-hybrid-rag-mcp/collections.toml` (or single-collection env vars) — never arbitrary filesystem paths.
2. **Root Containment & Symlink Guard**: `rag_get_document` calls `resolve_within_root()` using `Path.resolve()` and `relative_to()` to block `../` traversal and symlink escapes.
3. **Default Secret File Blocking**: `.env`, `.env.*`, `.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`, `id_rsa*`, `id_ed25519*`, `.ssh`/`.gnupg`/`.aws` segments, and filenames containing `secret` or `credential` are skipped automatically during ingest and denied on read.
4. **Parameterized SQL & Safe `EXPLAIN`**: All filter values (`folder`, `exclude_folders`, `tags`, `frontmatter`) use bound `%s` placeholders, `fts_config` is allowlisted, and `rag_explain` always ends with `ROLLBACK`.
5. **Model/Dimension Safety**: Mixing incompatible `embed_model`, `embed_dim`, or `fts_config` values raises an explicit error unless `--rebuild` is passed.
6. **Clean `stdio` Transport & Masked Errors**: Logs go exclusively to `sys.stderr`, and `mask_error_details=True` prevents leaking raw internal details over MCP.

> [!TIP]
> Keep `--host 127.0.0.1` when running `streamable-http` mode so your local knowledge index is never exposed on untrusted network interfaces.

---

## ⚙️ Configuration

| Category | Variable | Default | Description |
|---|---|---|---|
| **PostgreSQL** | `RAG_PGDSN` | *(unset)* | Full PostgreSQL URI or libpq DSN (overrides host/port/db/user/password). Tip: store in `~/.config/pgvector-hybrid-rag-mcp/.env` (`chmod 600`) |
| | `RAG_PGHOST` | `127.0.0.1` | PostgreSQL host |
| | `RAG_PGPORT` | `5434` | PostgreSQL port (`5433` for ephemeral benchmark) |
| | `RAG_PGDATABASE` | `rag_mcp` | Target database name |
| | `RAG_PGUSER` | `rag_mcp` | Database user |
| | `RAG_PGPASSWORD` | `rag_mcp_local_only` | Local database password (override for remote DBs) |
| | `RAG_PGSSLMODE` | *(unset)* | Optional TLS mode (`disable`, `allow`, `prefer`, `require`, `verify-ca`, `verify-full`) |
| | `RAG_PGCHANNEL_BINDING` | *(unset)* | Optional SCRAM channel binding (`disable`, `prefer`, `require`) |
| | `RAG_PGSSLROOTCERT` | *(unset)* | Optional CA bundle path or `system` |
| | `RAG_PGCONNECT_TIMEOUT` | `15` | Connection timeout in seconds (1–120; helpful for serverless cold starts) |
| **Container CLI** | `RAG_PGIMAGE` | `docker.io/pgvector/pgvector:pg17` | PostgreSQL + `pgvector` container image |
| | `RAG_PGCONTAINER` | `pgvector-hybrid-rag-db` | Persistent container name |
| | `RAG_PGVOLUME` | `pgvector-hybrid-rag-data` | Persistent data volume name |
| | `RAG_BENCH_CONTAINER` | `pgvector-hybrid-rag-bench` | Ephemeral benchmark container name |
| | `RAG_BENCH_PORT` | `5433` | Ephemeral benchmark port |
| | `RAG_CONTAINER_RUNTIME` | *(auto: podman → docker)* | Explicit container runtime (`podman` or `docker`) |
| **Models (ONNX)** | `RAG_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `fastembed` embedding model (384d, PT-BR/EN) |
| | `RAG_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3-int8` | Lazy-loaded cross-encoder reranker (INT8) |
| | `RAG_CACHE_DIR` | `~/.cache/pgvector-hybrid-rag-mcp/fastembed` | Local ONNX model cache directory |
| **Collections** | `RAG_COLLECTIONS_FILE` | `~/.config/pgvector-hybrid-rag-mcp/collections.toml` | External TOML registry of collections |
| | `RAG_DEFAULT_COLLECTION` | *(auto if single)* | Default collection name when omitted in queries |
| | `RAG_BATCH_SIZE` | `24` | Files embedded and committed per ingest batch |
| **Env Fallback** | `RAG_COLLECTION_NAME` | *(unset)* | Optional single-collection name (no TOML file needed) |
| | `RAG_COLLECTION_PATH` | *(unset)* | Optional single-collection directory path |
| | `RAG_COLLECTION_FTS_CONFIG` | `portuguese` | PostgreSQL text search config (`portuguese`, `english`, `simple`, `spanish`) |

---

## 🧩 Official Agent Skill (Agensi.io)

A companion **[pgvector Hybrid RAG MCP: HNSW Search, RRF & EXPLAIN](https://www.agensi.io/r/DAVIDEVARISTO?to=/skills/pgvector-hybrid-rag-mcp-hnsw-search-rrf-explain)** Agent Skill (`v1.2.1`, Free) is available on Agensi.io. It pairs with `pgvector-hybrid-rag-mcp` by adding step-by-step hybrid/multi-collection search workflows, `pgvector-rag db` container playbooks, `EXPLAIN (ANALYZE, BUFFERS)` tuning guides, read-only pre-flight checks, and client configuration generators (with optional `--pdf` and `--cloud-env`).

---

## 💻 Development & Contributing

### Local Setup

```bash
git clone https://github.com/david-evaristo/pgvector-hybrid-rag-mcp.git
cd pgvector-hybrid-rag-mcp
uv sync --extra dev --extra benchmark
cp .env.example .env
```

### Tests, Quality Checks & Packaging

```bash
# Unit tests with coverage (offline — no DB required)
uv run pytest --cov=pgvector_hybrid_rag_mcp -v

# Lint, strict type checks, and security scan
uv run ruff check .
uv run mypy src
uv run bandit -r src

# Integration tests + 5-stage benchmark (isolated ephemeral DB on port 5433)
uv run pgvector-rag db up --bench
RAG_PGPORT=5433 uv run pytest -m integration -v
RAG_PGPORT=5433 uv run pgvector-rag bench
uv run pgvector-rag db down --bench

# Build wheel/sdist and smoke-test isolated uvx execution
uv build
uvx --from . pgvector-hybrid-rag-mcp --help
uvx --from . pgvector-rag --help
```

### Releasing (SemVer + PyPI OIDC)

Releases follow [Semantic Versioning](https://semver.org/). Publishing a GitHub Release automatically tests, scans, builds, and publishes `pgvector-hybrid-rag-mcp` to PyPI via Trusted Publishing (`.github/workflows/publish.yml`):

```bash
git tag -a v0.2.2 -m "v0.2.2"
git push origin v0.2.2
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE). See [PRIVACY.md](PRIVACY.md) for local-first data handling and zero-telemetry details.
