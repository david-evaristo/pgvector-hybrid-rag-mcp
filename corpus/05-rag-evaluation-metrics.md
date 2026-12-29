# RAG Evaluation Metrics and Golden Datasets

## Measuring Coverage with Recall@5

`Recall@5` measures the fraction of all relevant chunks for a query that appear anywhere inside the top five retrieved results. In RAG systems where an LLM reads all top-5 passages into its context window, recall captures whether the necessary ground truth even reached the generator. A recall miss guarantees the downstream answer lacks supporting evidence, regardless of how fluent or expensive the language model is.

## Measuring Top-Rank Precision with MRR@5

Mean Reciprocal Rank (`MRR@5`) evaluates how high the first relevant passage sits in the ranked list, assigning `1 / rank` for hits in positions 1 through 5 and `0` otherwise. When only a single document answers a question, `MRR@5` distinguishes a retriever that places the right answer at position 1 (score `1.0`) from one that buries it at position 4 (score `0.25`). Higher `MRR` reduces prompt clutter and helps models attend to the authoritative source first.

## Graded Order Quality with nDCG@5

Normalized Discounted Cumulative Gain (`nDCG@5`) rewards pipelines that rank all relevant chunks near the top while applying a logarithmic discount (`1 / log2(rank + 1)`) to lower positions. Dividing by the ideal DCG normalizes the score between `0.0` and `1.0`, making queries with one relevant passage comparable to queries with two or three relevant passages. Binary `nDCG@5` complements `Recall@5` and `MRR@5` cleanly in side-by-side retrieval tables.

## Designing Stratified Golden Query Sets

A balanced golden evaluation dataset mixes distinct query classes rather than testing only easy keyword matches. Stratifying 30 labeled queries into 10 exact lexical lookups, 10 paraphrased conceptual questions, and 10 ambiguous multi-term queries prevents aggregate averages from hiding regressions. Each class reveals a different architectural strength: lexical wins on literal flags, vector lifts paraphrases, and hybrid fusion plus reranking targets ambiguous tie-breaking.

## Separating SQL and Reranking Latency Budgets

Reporting only end-to-end wall time blurs database tuning with neural inference overhead. Benchmark harnesses should record `p50` and `p95` percentiles separately for SQL retrieval, cross-encoder reranking, and total query duration. Using linear interpolation across sorted timings gives stable percentile estimates even on compact 30-query suites and makes hardware bottlenecks immediately actionable when moving from local CPU to GPU or larger clusters.

## Avoiding Leakage and Inflated Claims

Evaluation results remain trustworthy only when the golden query labels are tied deterministically to chunk IDs and reproduced from committed scripts. Never tune prompt wording or copy exact target sentences verbatim into semantic queries just to inflate recall scores. Publish honest side-by-side tables showing both where hybrid retrieval plus reranking wins and where a simpler lexical baseline remains faster or equally accurate.
