# MySQL Read-Only DBA Diagnostics Patterns

## Enforcing Read-Only SQL Validation

Diagnostic database assistants must strictly reject mutating statements before reaching the server. Beyond using a dedicated read-only MySQL account granted only `SELECT` and `SHOW VIEW`, application-layer validators parse statement prefixes, block multiple semicolon-separated commands, and strip comments that could hide `DROP`, `DELETE`, `UPDATE`, or `ALTER` clauses. Defense in depth ensures prompt mistakes or malformed queries never alter production tables.

## Eliminating Full Table Scans with EXPLAIN

Queries missing a matching composite index force InnoDB to scan millions of clustered index rows, saturating buffer pool pages and disk I/O. Running `EXPLAIN` or `EXPLAIN FORMAT=TREE` reveals `type: ALL`, huge `rows` estimates, and `Using filesort` or `Using temporary` flags. Adding a selective B-Tree index ordered by equality predicates before range predicates often converts multi-second scans into sub-millisecond index lookups.

## Diagnosing Error 1105 and Proxy Timeouts

In managed or proxied MySQL deployments, `Error 1105` frequently surfaces generic backend errors caused by aborted queries, oversized temporary result sets, or proxy read timeouts triggered by unindexed joins. Inspecting execution plans, lowering scanned row cardinality, and enforcing query timeouts prevents runaway aggregations from hitting `Error 1105` and degrading neighboring sessions during traffic spikes.

## Evaluating Index Cardinality and Selectivity

An index on a low-cardinality boolean or status column rarely helps the optimizer unless combined into a composite index with higher-selectivity keys or queried for a rare skew value. Checking `INFORMATION_SCHEMA.STATISTICS` cardinality alongside actual data distribution informs whether the optimizer will choose the index or ignore it in favor of a sequential scan. Periodic `ANALYZE TABLE` refreshes stale statistics after bulk loads.

## Safe Schema and Table Metadata Inspection

Reading table structures, foreign keys, and approximate row counts from `INFORMATION_SCHEMA` should avoid locking production DDL queues or triggering expensive exact `COUNT(*)` scans on huge InnoDB tables. Prefer `TABLE_ROWS` estimates for triage dashboards and restrict column sampling queries with explicit `LIMIT` clauses and session execution timeouts (`MAX_EXECUTION_TIME`) to protect latency-sensitive workloads.

## Structured Diagnostic Output for Agents

When an MCP server exposes MySQL diagnostics to an AI agent, returning compact deterministic JSON containing columns, bounded rows, execution duration, and truncation flags prevents context window bloat. Redacting credential strings and capping result sets at predictable row counts keeps token usage low and allows automated unit tests to validate tool contracts cleanly without guessing free-form prose formatting.
