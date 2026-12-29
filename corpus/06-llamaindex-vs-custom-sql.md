# LlamaIndex PGVectorStore Versus Custom SQL

## Wiring PGVectorStore with Hybrid Search

LlamaIndex abstracts PostgreSQL vector storage behind `PGVectorStore.from_params`, configuring SQLAlchemy connections, table prefixes (`data_<table_name>`), vector dimensions, and optional `hybrid_search=True` tsvector columns automatically. Passing `hnsw_kwargs` controls `HNSW` graph parameters (`hnsw_m`, `hnsw_ef_construction`, `hnsw_ef_search`, and `hnsw_dist_method`) from Python configuration rather than manual DDL statements. That reduces boilerplate when prototyping standard RAG pipelines quickly.

## Custom Embeddings and Node Postprocessors

LlamaIndex decouples retrieval orchestration from commercial LLM providers via abstract base classes. Subclassing `BaseEmbedding` wraps a local `fastembed` ONNX model without needing external API keys, and subclassing `BaseNodePostprocessor` plugs a local cross-encoder reranker directly into the node pipeline. Keeping retrieval-only benchmarks independent of chat generation ensures deterministic scoring, zero API cost, and reproducible latency comparisons.

## Transparency and EXPLAIN Observability

With custom `psycopg` SQL queries, developers control every `SET LOCAL` parameter, generated `tsvector` expression, `pg_trgm` window match, and `EXPLAIN (ANALYZE, BUFFERS)` plan directly. Inside a framework layer, inspecting the exact SQL emitted during hybrid retrieval requires enabling SQLAlchemy echo logging or diving into adapter source code. When debugging planner regressions or tuning `pg_trgm` alongside `HNSW`, explicit SQL stays significantly easier to audit.

## Boilerplate Versus Fine-Grained Control

Framework abstractions shine when a team needs uniform connectors across many document loaders, chunkers, vector backends, and evaluation callbacks. Custom Python plus SQL shines when PostgreSQL is already the core production store and exact ranking mechanics like cover-density scoring, trigram fallbacks, and deterministic `RRF k=60` fusion matter. Benchmarking both on the exact same corpus highlights the concrete trade-off between development speed and runtime precision.

## Dependency Weight and Version Coupling

Adding `llama-index-core` and `llama-index-vector-stores-postgres` pulls transitive dependencies including `sqlalchemy`, `asyncpg`, `psycopg2-binary`, `aiohttp`, and workflow packages. In contrast, a custom stack depends solely on `psycopg`, `pgvector`, and `fastembed`. Tracking dependency surface matters for container image size, cold-start memory on 8 GB RAM machines, and upgrade maintenance when framework APIs evolve between minor releases.

## Table Isolation and Fair Benchmarking

To keep custom SQL and LlamaIndex runs strictly comparable, load the exact same chunk texts, chunk IDs, and ONNX embeddings into separate tables inside the same PostgreSQL instance—for example `chunks` for custom SQL and `data_llamaindex_chunks` for `PGVectorStore`. Verify row counts after ingestion and evaluate both pipelines with the exact same `golden_queries.jsonl` scorer so differences reflect retrieval logic rather than mismatched preprocessing.
