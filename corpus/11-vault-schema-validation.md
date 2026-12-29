# Markdown Vault Schema Validation Patterns

## Frontmatter Schema v2.0 Contracts

Structured knowledge bases rely on strict YAML frontmatter contracts so automated views and dashboards filter notes reliably. Schema v2.0 definitions declare required keys (`type`, `title`, `status`, `category`, `up`, `tags`, `created`, `updated`), valid enum values, and type-specific extras such as `doc_kind` or `summary` length caps. Missing keys or mistyped enums silently hide notes from table views unless caught immediately by automated validation.

## Canonical Key Ordering and Safe Normalization

When multiple scripts and humans edit Markdown notes over time, frontmatter keys drift out of order and scalars occasionally become inconsistent with list fields. A safe normalizer rewrites keys in a canonical order, converts scalar tags or links into YAML lists when required, and preserves existing `permalink` and `aliases` fields untouched. Always offer an in-memory `--dry-run` preview before applying bulk formatting changes across a vault.

## Cross-Platform File Locking for Concurrent Logs

When several agent sessions append entries to the same daily engineering log simultaneously, unguarded read-modify-write operations drop updates or corrupt Markdown sections. Acquiring an exclusive cross-platform file lock around append transactions serializes concurrent writers cleanly across Linux, macOS, and Windows. Pairing file locking with idempotent deduplication ensures retried commands never insert duplicate log lines.

## Bidirectional Backlink Graph Integrity

Healthy note graphs distinguish unidirectional hierarchy links (`up:` pointing to an index note) from symmetric peer links (`related:`). Automated graph scanners verify zero orphan notes outside dashboards, flag broken wikilinks whose target files do not exist, and propose missing reciprocal backlinks in `related:`. Treating link checks like unit tests keeps documentation hubs navigable as note counts scale.

## Automated Secret Pattern Blocking

Engineering vaults must never store `.env` values, bearer tokens, API keys, private keys, or backup encryption passphrases. Running pre-write regex and entropy checks blocks sensitive strings before they touch disk or enter Git history. Zero-secret enforcement becomes doubly important when repository docs later serve as public RAG benchmark corpora or portfolio showcases.

## Dry-Run Previews and Non-Destructive Sync

Post-edit validation commands verify a single modified note's schema compliance, secret safety, and link integrity in milliseconds without modifying unrelated files. Keeping automated tools non-destructive—leaving Git commits for human review—strikes the right balance between fast agent-assisted documentation and full operator control over version history.
