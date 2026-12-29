# SQLite FTS5 Versus PostgreSQL pgvector

## Single-User Local Memory with SQLite WAL

Embedded SQLite excels for single-user desktop assistants, CLI caches, and local conversation logs that require zero server setup. Enabling Write-Ahead Logging via `PRAGMA journal_mode=WAL` lets concurrent readers proceed without blocking a single writer, reducing lock contention dramatically on local disks. Because the entire database lives in one file, backups and test fixtures remain trivial to snapshot and clean up.

## Lexical Search Using SQLite FTS5 BM25

SQLite's built-in `FTS5` virtual table implements inverted-index full-text search with built-in `BM25` relevance scoring. For exact phrase lookup, recent message recall, and keyword filtering inside a private assistant's history, `FTS5` delivers sub-millisecond latency with virtually zero RAM overhead. However, like PostgreSQL `tsvector`, `FTS5` cannot retrieve conceptual paraphrases that share no vocabulary with stored notes.

## Multi-User Concurrent Hybrid Retrieval

When multiple services, workers, or users query a shared knowledge base concurrently alongside semantic embeddings, PostgreSQL with `pgvector` outperforms embedded files. PostgreSQL provides MVCC isolation, fine-grained transactional GUCs (`SET LOCAL`), connection pooling, `pg_trgm` substring indexes, and `HNSW` approximate nearest neighbor graphs inside a single ACID datastore without synchronizing two separate databases.

## Architectural Separation of Memory and Benchmarks

A private agent's conversational memory (`SqliteMemoryService` using `SQLite/FTS5`) serves a different lifecycle than a public portfolio RAG benchmark. Keeping the two repositories decoupled prevents private chat histories or local paths from leaking into published evaluation corpora, while allowing each project to pick the simplest storage engine matched to its actual concurrency and semantic search requirements.

## Disk I/O Characteristics on Mechanical HDDs

On 5400 RPM spinning hard drives, random page seeks dominate tail latency for both SQLite and PostgreSQL indexes. Compact row formats, `WAL` sequential appends, and keeping working sets inside page cache (`shared_buffers` plus OS buff/cache) keep small benchmarks responsive. Avoiding unnecessary index rebuilds and keeping benchmark containers ephemeral minimizes disk fragmentation and sustained background I/O.

## Choosing the Right Retrieval Stack

Select plain `SQLite` plus `FTS5` when data is single-user, exact-match oriented, and must run with zero external services. Adopt PostgreSQL with `tsvector`, `pg_trgm`, and `pgvector` `HNSW` when queries mix exact identifiers with conceptual paraphrases or require multi-user ACID consistency. Add `RRF` fusion and cross-encoder reranking only after golden dataset metrics confirm the extra complexity improves `MRR@5` or `nDCG@5` meaningfully.
