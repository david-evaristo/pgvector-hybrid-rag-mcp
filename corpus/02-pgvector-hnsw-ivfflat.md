# pgvector Indexing with HNSW and IVFFlat

## Vector Storage and Distance Operators

The `pgvector` extension adds fixed-dimension vector columns such as `vector(384)` for compact CPU embeddings or `vector(768)` and `vector(1024)` for heavier multilingual models. Three core operators cover common geometries: `<=>` computes cosine distance, `<->` computes Euclidean L2 distance, and `<#>` returns the negative inner product. For normalized text embeddings like `BAAI/bge-small-en-v1.5`, index the column with the `vector_cosine_ops` operator class so order-by clauses match the index definition.

## HNSW Graph Structure and Build Parameters

Hierarchical Navigable Small World (`HNSW`) indexes organize vectors into multi-layered proximity graphs. At index build time, two parameters control graph quality, build duration, and memory footprint: `m` sets the maximum number of bidirectional links per node per layer (default 16), and `ef_construction` sets the dynamic candidate list size explored while inserting edges (default 64). Larger values increase graph connectivity and recall at the cost of slower index construction and larger disk relations.

## Query-Time Recall Tuning with hnsw.ef_search

Once an `HNSW` index exists, query-time recall can be tuned without rebuilding the graph by setting `hnsw.ef_search` (default 40). Raising `hnsw.ef_search` to 100 or 200 instructs the graph traversal to keep a wider beam of candidates before returning the top-k neighbors. Use `SET LOCAL hnsw.ef_search = 100` inside a read transaction to avoid leaking session state across pooled connections.

## IVFFlat Inverted Lists and Probes

`IVFFlat` partitions the vector space into `lists` Voronoi cells using k-means clustering during index creation. At query time, `ivfflat.probes` determines how many nearby centroids are scanned (default 1). Unlike `HNSW`, `IVFFlat` builds faster and uses less memory during construction, making it attractive for very large static imports. However, it requires representative rows to be loaded before index creation and tends to suffer lower recall when `probes` is too small.

## Memory Footprint and Build Trade-Offs

On constrained machines with 8 GB RAM and mechanical disks, `HNSW` index size scales linearly with vector count and dimension. Keeping embeddings at 384 dimensions keeps both table heap pages and graph edges compact enough to fit inside PostgreSQL `shared_buffers`. Monitor actual relation sizes using `pg_relation_size()` and `pg_size_pretty()` after index creation so disk growth and cache pressure remain transparent.

## Small-Table Planner Behavior and enable_seqscan

When a benchmark table holds fewer than a few hundred rows, PostgreSQL's cost-based optimizer frequently chooses a `Seq Scan` over an `HNSW` or `IVFFlat` index because scanning a handful of heap pages sequentially is genuinely cheaper than traversing index structures. When validating that an approximate nearest neighbor index is wired correctly with matching operator classes, run a diagnostic `EXPLAIN (ANALYZE, BUFFERS)` with `SET LOCAL enable_seqscan = off` alongside the default planner plan, and always report both transparently.
