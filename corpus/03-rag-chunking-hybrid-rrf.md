# RAG Chunking and Hybrid Retrieval with RRF

## Heading-Aware Markdown Chunking

Fixed-character splitting often cuts code blocks, SQL statements, and argument tables in half, stripping crucial context from retrieved passages. Heading-aware chunking splits technical Markdown documents along `##` and `###` boundaries first so each chunk represents one coherent topic. Storing metadata such as `doc_id`, `section`, `source`, and `char_len` alongside each chunk makes citations auditable and enables deterministic dataset evaluation across experiments.

## Sliding Window Overlap for Long Sections

Occasionally a single Markdown heading exceeds the target budget of 300 to 500 tokens. Splitting that oversized section with a sliding window and an overlap of roughly 45 to 60 tokens ensures sentences and definitions straddling the boundary appear intact in at least one window. Keeping overlap moderate avoids bloating the index with duplicate embeddings and prevents redundant top-k results from crowding out distinct evidence.

## Failure Modes of Pure Lexical Retrieval

Keyword-based retrieval excels at exact identifiers, error numbers, and CLI flags, yet struggles when users phrase questions conceptually. A reader asking how to keep a local database container from lingering in memory after reboot shares few exact terms with a section discussing rootless `--rm` lifecycle policies. Pure lexical scoring returns zero or noisy hits in those paraphrased scenarios, creating a recall ceiling that synonym lists alone cannot easily fix.

## Failure Modes of Pure Dense Vector Retrieval

Dense bi-encoder embeddings compress an entire paragraph into one fixed-length vector, smoothing out rare identifiers and subtle negations. Queries containing exact configuration keys, SQL error codes, or acronyms may land near generic passages discussing the same broad topic rather than the single section mentioning that literal token. Hybrid architectures acknowledge this asymmetry instead of forcing one retriever to handle every query class.

## Reciprocal Rank Fusion Formula and Constant k

Reciprocal Rank Fusion (`RRF`) merges heterogeneous ranked lists without calibrating incompatible score scales like `ts_rank_cd` and cosine similarity. Each document accumulates `sum(1 / (k + rank))` across the lists where it appears, using 1-indexed ranks and a smoothing constant `k = 60`. Setting `k = 60` prevents a single retriever's rank-1 outlier from dominating consensus candidates that rank consistently near the top in both lexical and vector pipelines.

## Candidate Pool Sizing Before Reranking

A hybrid retriever feeding a second-stage reranker should cast a wider net than the final number of displayed answers. Fetching the top-30 lexical hits and top-30 vector hits, then fusing them via `RRF` into a top-20 candidate pool, maximizes recall before expensive pairwise scoring runs. Deterministic tie-breaking by ascending `chunk_id` keeps benchmark outputs reproducible when two passages earn identical fusion scores.
