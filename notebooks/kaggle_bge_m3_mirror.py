"""Optional Level 2 mirror benchmark for Kaggle GPU T4 (BAAI/bge-m3 + bge-reranker-v2-m3).

Upload `data/corpus_chunks.jsonl` and `data/golden_queries.jsonl` from this repository
to a Kaggle dataset (or working directory), enable a T4 GPU accelerator, and run:

    pip install -q FlagEmbedding numpy

This script evaluates the exact same corpus and stratified golden dataset using
multilingual dense embeddings (`BAAI/bge-m3`) and cross-encoder reranking
(`BAAI/bge-reranker-v2-m3`), so metrics can be compared apples-to-apples against
the local CPU ONNX baseline (`BAAI/bge-small-en-v1.5` + `Xenova/ms-marco-MiniLM-L-6-v2`).
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path


def recall_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def mrr_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    for rank, cid in enumerate(retrieved[:k], start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r, cid in enumerate(retrieved[:k], 1) if cid in relevant)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    import numpy as np
    from FlagEmbedding import FlagModel, FlagReranker

    data_dir = Path("data")
    chunks = load_jsonl(data_dir / "corpus_chunks.jsonl")
    queries = load_jsonl(data_dir / "golden_queries.jsonl")

    chunk_ids = [c["chunk_id"] for c in chunks]
    chunk_texts = [f"{c['section']}\n\n{c['content']}" for c in chunks]

    print(f"Loaded {len(chunks)} chunks and {len(queries)} queries.")
    embedder = FlagModel("BAAI/bge-m3", use_fp16=True)
    reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)

    t0 = time.perf_counter()
    doc_embs = embedder.encode(chunk_texts, batch_size=16)
    doc_embs = doc_embs / np.linalg.norm(doc_embs, axis=1, keepdims=True)
    print(f"Embedded corpus in {time.perf_counter() - t0:.2f}s")

    stages: dict[str, dict[str, list[float]]] = {
        "bge-m3_dense": defaultdict(list),
        "bge-m3_rerank_v2": defaultdict(list),
    }

    for q in queries:
        rel = set(q["relevant_chunk_ids"])
        q_emb = embedder.encode([q["query"]])[0]
        q_emb = q_emb / np.linalg.norm(q_emb)
        scores = doc_embs @ q_emb
        top_idx = np.argsort(-scores)[:20]
        dense_ids = [chunk_ids[i] for i in top_idx]

        pairs = [(q["query"], chunk_texts[i]) for i in top_idx]
        rr_scores = reranker.compute_score(pairs, normalize=True)
        reranked_idx = [
            i for _, i in sorted(zip(rr_scores, top_idx, strict=True), reverse=True)
        ]
        rr_ids = [chunk_ids[i] for i in reranked_idx[:5]]

        for name, ids in (("bge-m3_dense", dense_ids[:5]), ("bge-m3_rerank_v2", rr_ids)):
            stages[name]["recall@5"].append(recall_at_k(ids, rel, 5))
            stages[name]["mrr@5"].append(mrr_at_k(ids, rel, 5))
            stages[name]["ndcg@5"].append(ndcg_at_k(ids, rel, 5))

    print("\n| Stage | Recall@5 | MRR@5 | nDCG@5 |")
    print("|-------|----------|-------|--------|")
    for name, metrics in stages.items():
        r = sum(metrics["recall@5"]) / len(queries)
        m = sum(metrics["mrr@5"]) / len(queries)
        n = sum(metrics["ndcg@5"]) / len(queries)
        print(f"| {name} | {r:.3f} | {m:.3f} | {n:.3f} |")


if __name__ == "__main__":
    main()
