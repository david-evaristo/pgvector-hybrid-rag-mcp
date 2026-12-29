# Cross-Encoder Reranking for RAG Pipelines

## Bi-Encoder Versus Cross-Encoder Interaction

A bi-encoder embeds the query and each document independently into separate dense vectors. Because document embeddings are precomputed offline, retrieval reduces to a fast vector distance lookup. However, compressing each passage before seeing the question discards fine-grained token-to-token attention between query terms and candidate phrases. A cross-encoder evaluates the concatenated `[query, passage]` pair jointly through self-attention layers, catching exact constraints, modifiers, and subtle distinctions that two-tower models miss.

## Selecting Lightweight CPU ONNX Rerankers

On developer laptops without CUDA GPUs, PyTorch checkpoints add gigabytes of dependencies and heavy RAM overhead. Quantized or ONNX-exported models served through `fastembed` and `onnxruntime` avoid installing PyTorch entirely. For English technical benchmarks, `Xenova/ms-marco-MiniLM-L-6-v2` delivers strong pairwise precision with a small memory footprint, while multilingual deployments targeting Portuguese and English often evaluate `BAAI/bge-reranker-base` or `BAAI/bge-reranker-v2-m3` on GPU notebooks.

## Top-20 to Top-5 Two-Stage Latency Budget

Running a cross-encoder over an entire corpus is computationally prohibitive because inference cost grows linearly with candidate count. A two-stage pipeline uses PostgreSQL lexical plus `pgvector` `HNSW` plus `RRF` to narrow thousands of chunks down to 20 candidates in milliseconds, then applies the cross-encoder strictly to those 20 pairs to produce the final top-5 ranking. Tracking SQL milliseconds separately from rerank milliseconds exposes the exact cost of pairwise neural scoring.

## Handling Ambiguous Multi-Term Queries

When several chunks share the same high-frequency nouns—such as `index`, `latency`, `PostgreSQL`, or `validation`—both lexical matchers and bi-encoders can pull plausible distractors ahead of the exact answer. Cross-encoders shine on these ambiguous multi-term queries because joint attention verifies whether the passage actually answers the relationship asked by the question rather than merely repeating scattered keywords.

## Multilingual Upgrade Path on Free GPU Notebooks

Small English-centric ONNX models run quickly on CPU, yet cross-lingual Portuguese-to-English or pure Portuguese jargon may lose ranking accuracy. Exporting the chunk corpus and labeled golden query set to JSONL makes it straightforward to run a mirror notebook on a free Kaggle GPU T4 instance using `BAAI/bge-m3` embeddings and `BAAI/bge-reranker-v2-m3`, comparing metrics apples-to-apples against the local CPU baseline without altering the database schema format.

## Guarding Against Reranker Over-Confidence

Reranking can only reorder candidates that entered the top-20 pool; it cannot rescue a relevant chunk that stage one failed to retrieve. Moreover, on exact literal flag lookups where lexical ranking already placed the correct document at rank 1, an imperfect cross-encoder occasionally swaps it down slightly. Always evaluate both before-rerank (`RRF`) and after-rerank metrics broken down by query category instead of assuming the extra latency helps uniformly.
