# Privacy Policy — `pgvector-hybrid-rag-mcp`

**Effective Date:** 2027-01-01

## Local-First Execution

`pgvector-hybrid-rag-mcp` is an open-source, local-first Model Context Protocol (MCP) server and CLI that runs directly on your machine (via `stdio` or a locally bound `streamable-http` server) against your local PostgreSQL + `pgvector` database. It collects **zero telemetry, analytics, crash reports, or usage data**, and never transmits your notes, documents, embeddings, or credentials to the maintainer or any third party.

## Data Scope & Sandbox Boundaries

- **External collection & env config:** Private collection paths live outside the Git repository (`~/.config/pgvector-hybrid-rag-mcp/collections.toml`). Optional user-wide database credentials (such as `RAG_PGDSN` for a remote PostgreSQL server like Neon) live outside Git in `~/.config/pgvector-hybrid-rag-mcp/.env` (`chmod 600`).
- **Fail-closed ingestion & reading:** `rag_ingest` accepts only pre-configured collection names (never arbitrary paths). `rag_get_document` enforces symlink-safe containment within the configured collection root.
- **Secret file blocking:** `.env`, `.env.*`, key/certificate files (`.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`), SSH/cloud credential folders, and filenames containing `secret` or `credential` are blocked by default.
- **Local storage:** Document metadata, chunks, full-text vectors, and dense embeddings are stored solely in your configured PostgreSQL instance (by default a local rootless Podman volume bound to `127.0.0.1:5434`).

## Network Activity

`pgvector-hybrid-rag-mcp` performs **no outbound telemetry**. Outbound network activity occurs only in two explicit user-initiated situations:

1. **One-time ONNX model download:** `fastembed` downloads the configured embedding/reranker models from Hugging Face into your local cache (`~/.cache/pgvector-hybrid-rag-mcp/fastembed`). Once cached, inference runs completely offline on CPU.
2. **Database connection:** Connects only to the PostgreSQL endpoint explicitly configured via `RAG_PGDSN` or `RAG_PGHOST` / `RAG_PGPORT` (default `127.0.0.1:5434`; optional TLS `verify-full` / `channel_binding=require` when connecting to a remote PostgreSQL server).

Any search snippets or documents returned by MCP tools are passed back to the MCP client you chose (e.g., Claude Desktop, Claude Code, Cursor, or another LLM host) and are governed by that client's privacy policy.

## Contact

For privacy or security questions, please open an issue at:
https://github.com/david-evaristo/pgvector-hybrid-rag-mcp/issues
