# FastAPI and Async PostgreSQL with psycopg v3

## Connection Pooling with psycopg v3

Modern Python services integrate PostgreSQL cleanly through `psycopg` v3, which supports both synchronous scripts and `asyncio` connection pools in a single API. Configuring explicit `min_size`, `max_size`, and acquisition timeouts prevents bursty API traffic from exhausting `max_connections` on PostgreSQL servers. Pre-registering the `pgvector` type adapter inside the pool's `configure` callback avoids encoding vectors as slow ad-hoc strings on every request.

## Prepared Statements and Plan Caching

Repeated parameterized queries executed with `psycopg` v3 benefit from server-side prepared statements, skipping SQL parsing and rewrite overhead on hot paths. However, generic plans can occasionally hurt skewed predicates where custom plans choose a better index. Benchmark hot retrieval endpoints with `EXPLAIN (ANALYZE, BUFFERS)` before forcing aggressive prepare thresholds globally across mixed analytical and point-lookup queries.

## Transaction-Scoped GUCs with SET LOCAL

Connection poolers reuse backend sessions across unrelated requests, so session-wide `SET` commands leak state between tenants. Always apply tuning overrides—such as `SET LOCAL hnsw.ef_search = 100`, `SET LOCAL pg_trgm.similarity_threshold = 0.25`, or `SET LOCAL enable_seqscan = off` during diagnostics—inside an explicit transaction block. PostgreSQL resets every `SET LOCAL` parameter automatically on commit or rollback.

## Enforcing statement_timeout for Tail Latency

Unbounded search queries or accidental cross joins tie up pool workers and cause cascading HTTP 504 timeouts across FastAPI endpoints. Setting `statement_timeout` (for example `SET LOCAL statement_timeout = '2000ms'`) bounds worst-case SQL execution inside the database engine itself instead of relying solely on client-side HTTP cancellation, freeing server CPU and buffer locks promptly when a query misbehaves.

## Structured Error Responses and Retries

Map PostgreSQL SQLSTATE error codes such as `57014` (`query_canceled` from `statement_timeout`) or `53300` (`too_many_connections`) to predictable JSON error envelopes with appropriate HTTP status codes (`504`, `503`) and safe retry hints. Avoid retrying non-idempotent writes or malformed SQL syntax errors blindly, and keep raw connection strings or stack traces out of external API responses.

## Separating I/O Retrieval from CPU Reranking

In an async web service serving hybrid RAG search, database calls are non-blocking network I/O while ONNX cross-encoder inference is CPU-bound work. Running pairwise reranking directly on the main `asyncio` event loop stalls concurrent health checks and fast lexical lookups. Offload CPU-heavy reranking to a bounded thread pool executor or dedicated worker process and log SQL time separately from rerank time.
