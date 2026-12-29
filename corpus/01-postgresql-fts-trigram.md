# PostgreSQL Full-Text Search and Trigram Indexing

## Document Vectors with tsvector and GIN

PostgreSQL stores preprocessed lexemes in the `tsvector` column type. A generated stored column built with `to_tsvector('english', section || ' ' || content)` removes stopwords and applies stemming automatically whenever a row is inserted or updated. Pair that column with a `GIN` (Generalized Inverted Index) when read throughput matters more than write amplification: `GIN` lookups visit only the posting lists for matching tokens, whereas `GiST` produces smaller indexes that require rechecking false positives against heap tuples.

## Ranking Lexical Matches with ts_rank_cd

When queries contain multiple keywords, `websearch_to_tsquery('english', query)` parses user-friendly phrases, negations, and boolean operators without throwing syntax errors on punctuation. Scoring candidates with `ts_rank_cd(tsv, tsquery)` applies cover-density ranking, rewarding documents where matched tokens appear close together. Cover-density scoring works well for exact flags and API names, though it remains blind to synonyms that do not share the same lexeme stem.

## Substring Matching via pg_trgm

Exact tokenizers fail on typos, hyphenated flags, SQL error codes, and dotted configuration keys such as `hnsw.ef_search`. Enabling the `pg_trgm` extension breaks text into overlapping three-character sequences. A `GIN` index using the `gin_trgm_ops` operator class accelerates `ILIKE`, regex matches, and trigram similarity operators so partial identifiers can be retrieved quickly without falling back to a sequential scan.

## Tuning Similarity Thresholds and word_similarity

The `pg_trgm` module exposes two complementary scoring functions: `similarity(a, b)` compares the entire length of both strings, while `word_similarity(query, document)` finds the best matching window inside a longer passage. For long RAG chunks, `word_similarity` avoids penalizing relevant paragraphs simply because they contain hundreds of words. Adjust `pg_trgm.similarity_threshold` carefully per transaction with `SET LOCAL` when using the `%` operator to balance precision against recall.

## Inspecting Plans with EXPLAIN (ANALYZE, BUFFERS)

Query latency alone hides I/O waste and planner mistakes. Always run `EXPLAIN (ANALYZE, BUFFERS)` inside a transaction to inspect actual row counts, loop multipliers, and shared buffer hits versus disk reads. On spinning hard drives, a misestimated `Seq Scan` that triggers physical reads hurts tail latency far more than CPU parsing overhead, while high `shared hit` counts indicate warm cache behavior.

## Blending Stemmed FTS and Trigram Scores

Production PostgreSQL lexical retrieval often blends `ts_rank_cd` with `word_similarity` in a single query. FTS captures English morphological variants across multi-word questions, while trigram similarity rescues dotted GUC names, punctuation-heavy CLI flags, and slight spelling errors. Normalize or weight both components conservatively before passing top lexical candidates into Reciprocal Rank Fusion alongside dense vector hits.
