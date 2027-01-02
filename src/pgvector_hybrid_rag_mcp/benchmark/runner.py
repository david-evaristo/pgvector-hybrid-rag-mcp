"""End-to-end 5-stage comparative retrieval benchmark runner."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pgvector_hybrid_rag_mcp.benchmark.metrics import (
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from pgvector_hybrid_rag_mcp.config import Settings
from pgvector_hybrid_rag_mcp.core.chunker import Chunk, load_corpus
from pgvector_hybrid_rag_mcp.core.embeddings import LocalEmbedder, LocalReranker
from pgvector_hybrid_rag_mcp.core.retrieval import (
    SearchFilters,
    SearchResult,
    explain_search,
    search_hybrid_rerank,
    search_hybrid_rrf,
    search_lexical,
    search_vector,
)
from pgvector_hybrid_rag_mcp.db.connection import connect
from pgvector_hybrid_rag_mcp.db.repository import (
    PreparedChunk,
    PreparedDocument,
    analyze_tables,
    upsert_document_batch,
)
from pgvector_hybrid_rag_mcp.db.schema import (
    ensure_schema,
    measure_index_sizes,
    upsert_collection_meta,
)

BENCH_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BENCH_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
BENCH_COLLECTION = "benchmark_en"


def _export_chunks_jsonl(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def _load_golden(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _evaluate_stage(
    name: str,
    queries: list[dict[str, Any]],
    run_fn: Callable[[dict[str, Any]], SearchResult],
    k: int = 5,
) -> dict[str, Any]:
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    sql_ms_list: list[float] = []
    rerank_ms_list: list[float] = []
    total_ms_list: list[float] = []
    by_category: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for q in queries:
        relevant = set(q["relevant_chunk_ids"])
        result = run_fn(q)
        ids = result.chunk_ids

        r = recall_at_k(ids, relevant, k=k)
        m = mrr_at_k(ids, relevant, k=k)
        n = ndcg_at_k(ids, relevant, k=k)

        recalls.append(r)
        mrrs.append(m)
        ndcgs.append(n)
        sql_ms_list.append(result.sql_ms)
        rerank_ms_list.append(result.rerank_ms)
        total_ms_list.append(result.total_ms)

        cat = str(q["category"])
        by_category[cat]["recall@5"].append(r)
        by_category[cat]["mrr@5"].append(m)
        by_category[cat]["ndcg@5"].append(n)

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "stage": name,
        "recall@5": _mean(recalls),
        "mrr@5": _mean(mrrs),
        "ndcg@5": _mean(ndcgs),
        "sql_p50_ms": round(percentile(sql_ms_list, 50), 2),
        "sql_p95_ms": round(percentile(sql_ms_list, 95), 2),
        "rerank_p50_ms": round(percentile(rerank_ms_list, 50), 2),
        "rerank_p95_ms": round(percentile(rerank_ms_list, 95), 2),
        "total_p50_ms": round(percentile(total_ms_list, 50), 2),
        "total_p95_ms": round(percentile(total_ms_list, 95), 2),
        "by_category": {
            cat: {metric: _mean(vals) for metric, vals in metrics.items()}
            for cat, metrics in sorted(by_category.items())
        },
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Benchmark Results — `pgvector-hybrid-rag-mcp`",
        "",
        f"- **Corpus chunks:** {report['corpus']['chunk_count']}",
        (
            f"- **Golden queries:** {report['corpus']['query_count']} "
            "(10 lexical / 10 semantic / 10 ambiguous)"
        ),
        f"- **Embedding model:** `{report['models']['embed']}` (384 dims, CPU ONNX)",
        f"- **Reranker model:** `{report['models']['rerank']}` (CPU ONNX)",
        "",
        "## Overall Metrics & Latency",
        "",
        (
            "| Stage | Recall@5 | MRR@5 | nDCG@5 | SQL p50/p95 (ms) "
            "| Rerank p50/p95 (ms) | Total p50/p95 (ms) |"
        ),
        (
            "|-------|----------|-------|--------|------------------"
            "|---------------------|--------------------|"
        ),
    ]
    for s in report["stages"]:
        lines.append(
            f"| {s['stage']} | {s['recall@5']:.3f} | {s['mrr@5']:.3f} | {s['ndcg@5']:.3f} "
            f"| {s['sql_p50_ms']:.2f} / {s['sql_p95_ms']:.2f} "
            f"| {s['rerank_p50_ms']:.2f} / {s['rerank_p95_ms']:.2f} "
            f"| {s['total_p50_ms']:.2f} / {s['total_p95_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Query Category (`MRR@5` / `Recall@5`)",
            "",
            "| Stage | Lexical | Semantic | Ambiguous |",
            "|-------|---------|----------|-----------|",
        ]
    )
    for s in report["stages"]:
        lex = s["by_category"]["lexical"]
        sem = s["by_category"]["semantic"]
        amb = s["by_category"]["ambiguous"]
        lines.append(
            f"| {s['stage']} "
            f"| {lex['mrr@5']:.3f} / {lex['recall@5']:.3f} "
            f"| {sem['mrr@5']:.3f} / {sem['recall@5']:.3f} "
            f"| {amb['mrr@5']:.3f} / {amb['recall@5']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Build Times & Disk Footprint",
            "",
            f"- **Corpus embedding (CPU ONNX):** {report['timings_ms']['embed_corpus']:.1f} ms",
            (
                "- **DB ingest (docs + chunks + HNSW/GIN):** "
                f"{report['timings_ms']['db_ingest']:.1f} ms"
            ),
        ]
    )
    if report.get("llamaindex"):
        lines.append(
            f"- **LlamaIndex ingest + HNSW ({report['llamaindex']['row_count']} rows):** "
            f"{report['llamaindex']['ingest_ms']:.1f} ms"
        )
    lines.extend(
        [
            "",
            "| Relation | Size (pretty) | Bytes |",
            "|----------|---------------|-------|",
        ]
    )
    for name, info in report["index_sizes_hnsw"].items():
        lines.append(f"| `{name}` | {info['pretty']} | {info['bytes']} |")

    lines.extend(
        [
            "",
            "## `EXPLAIN (ANALYZE, BUFFERS)` — HNSW Vector Search",
            "",
            "### Default planner (small benchmark table)",
            "```text",
            *report["explain"]["hnsw_default"],
            "```",
            "",
            "### Forced index scan (`SET LOCAL enable_seqscan = off`)",
            "```text",
            *report["explain"]["hnsw_forced_index"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _resolve_benchmark_settings(*, allow_remote: bool = False) -> Settings:
    """Resolve isolated local benchmark settings unless ``allow_remote=True``.

    By default this bypasses user-wide ``.env`` files (such as a cloud ``RAG_PGDSN``)
    so running ``pgvector-rag bench`` never writes ``benchmark_en`` or LlamaIndex tables
    into a production/cloud PostgreSQL database accidentally.
    """
    if allow_remote:
        env_dsn = os.environ.get("RAG_PGDSN", "").strip()
        if env_dsn:
            return Settings()
        return Settings(pgport=int(os.environ.get("RAG_PGPORT", "5433")))

    base = Settings.model_validate({})
    bench_host = os.environ.get("RAG_BENCH_HOST", "127.0.0.1").strip() or "127.0.0.1"
    if bench_host.lower() not in _LOOPBACK_HOSTS:
        raise RuntimeError(
            f"Benchmark target host {bench_host!r} is remote. "
            "Start the ephemeral local container with 'pgvector-rag db up --bench' "
            "or pass --allow-remote explicitly."
        )
    bench_port = int(os.environ.get("RAG_PGPORT", str(base.bench_port)))
    return Settings.model_validate(
        {
            "pgdsn": None,
            "pghost": bench_host,
            "pgport": bench_port,
            "pgdatabase": os.environ.get("RAG_PGDATABASE", base.pgdatabase),
            "pguser": os.environ.get("RAG_PGUSER", base.pguser),
            "pgpassword": os.environ.get("RAG_PGPASSWORD", base.pgpassword),
            "pgsslmode": None,
            "pgchannel_binding": None,
            "pgsslrootcert": None,
            "cache_dir": base.cache_dir,
        }
    )


def run_benchmark(
    *,
    skip_llamaindex: bool = False,
    allow_remote: bool = False,
) -> dict[str, Any]:
    root = Path.cwd()
    corpus_dir = root / "corpus"
    data_dir = root / "data"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    settings = _resolve_benchmark_settings(allow_remote=allow_remote)
    embed_model = os.environ.get("RAG_BENCH_EMBED_MODEL", BENCH_EMBED_MODEL)
    rerank_model = os.environ.get("RAG_BENCH_RERANK_MODEL", BENCH_RERANK_MODEL)

    print("1/5 Loading public corpus and golden queries...")
    chunks = load_corpus(corpus_dir)
    _export_chunks_jsonl(chunks, data_dir / "corpus_chunks.jsonl")
    queries = _load_golden(data_dir / "golden_queries.jsonl")
    print(f"    Loaded {len(chunks)} chunks and {len(queries)} queries.")

    print(f"2/5 Loading ONNX models ({embed_model} + {rerank_model})...")
    embedder = LocalEmbedder(model_name=embed_model, cache_dir=settings.cache_dir)
    reranker = LocalReranker(model_name=rerank_model, cache_dir=settings.cache_dir)

    chunk_texts = [f"{c.section}\n\n{c.content}" for c in chunks]
    t0 = time.perf_counter()
    chunk_embeddings = embedder.embed_texts(chunk_texts, batch_size=32)
    embed_ms = (time.perf_counter() - t0) * 1000.0
    query_embeddings = {q["query_id"]: embedder.embed_query(q["query"]) for q in queries}

    print(f"3/5 Ingesting into PostgreSQL ({settings.pghost}:{settings.pgport})...")
    by_doc: dict[str, list[tuple[Chunk, list[float]]]] = defaultdict(list)
    for ch, emb in zip(chunks, chunk_embeddings, strict=True):
        by_doc[ch.source].append((ch, emb))

    prepared_docs: list[PreparedDocument] = []
    for source, pairs in sorted(by_doc.items()):
        prep_chunks = [
            PreparedChunk(
                chunk_id=ch.chunk_id,
                section=ch.section,
                heading_path=ch.heading_path,
                chunk_index=ch.chunk_index,
                char_len=ch.char_len,
                content=ch.content,
                search_text=ch.search_text,
                embedding=emb,
                header_text=ch.header_text,
            )
            for ch, emb in pairs
        ]
        prepared_docs.append(
            PreparedDocument(
                rel_path=source,
                folder="",
                title=pairs[0][0].doc_id,
                sha256="bench",
                mtime=0.0,
                char_len=sum(ch.char_len for ch, _ in pairs),
                frontmatter={},
                tags=[],
                chunks=prep_chunks,
            )
        )

    filters = SearchFilters(collection=BENCH_COLLECTION)
    conn = connect(settings)
    print(
        f"    Connected to {conn.info.host}:{conn.info.port}/{conn.info.dbname}"
    )
    try:
        ensure_schema(conn, embed_dim=len(chunk_embeddings[0]))
        upsert_collection_meta(
            conn,
            name=BENCH_COLLECTION,
            fts_config="english",
            embed_model=embed_model,
            embed_dim=len(chunk_embeddings[0]),
            rebuild=True,
        )
        t_ingest = time.perf_counter()
        upsert_document_batch(conn, BENCH_COLLECTION, "english", prepared_docs)
        analyze_tables(conn)
        ingest_ms = (time.perf_counter() - t_ingest) * 1000.0
        sizes_hnsw = measure_index_sizes(conn)

        sample_emb = query_embeddings[queries[0]["query_id"]]
        explain_default = explain_search(
            conn, queries[0]["query"], sample_emb, filters, mode="vector", ef_search=40
        )
        explain_forced = explain_search(
            conn,
            queries[0]["query"],
            sample_emb,
            filters,
            mode="vector",
            ef_search=40,
            force_index=True,
        )

        print("4/5 Evaluating retrieval stages...")
        stages: list[dict[str, Any]] = [
            _evaluate_stage(
                "1. Lexical (tsvector + unaccent + pg_trgm)",
                queries,
                lambda q: search_lexical(conn, q["query"], filters, fts_config="english", limit=20),
            ),
            _evaluate_stage(
                "2a. Vector HNSW (ef_search=40)",
                queries,
                lambda q: search_vector(
                    conn, query_embeddings[q["query_id"]], filters, limit=20, ef_search=40
                ),
            ),
            _evaluate_stage(
                "2b. Vector HNSW (ef_search=100)",
                queries,
                lambda q: search_vector(
                    conn, query_embeddings[q["query_id"]], filters, limit=20, ef_search=100
                ),
            ),
            _evaluate_stage(
                "3. Hybrid RRF (k=60, top-20)",
                queries,
                lambda q: search_hybrid_rrf(
                    conn,
                    query=q["query"],
                    query_embedding=query_embeddings[q["query_id"]],
                    filters=filters,
                    fts_config="english",
                    top_k=20,
                    ef_search=40,
                ),
            ),
            _evaluate_stage(
                "4. Hybrid RRF + Cross-Encoder",
                queries,
                lambda q: search_hybrid_rerank(
                    conn,
                    query=q["query"],
                    query_embedding=query_embeddings[q["query_id"]],
                    filters=filters,
                    reranker=reranker,
                    fts_config="english",
                    pool_size=20,
                    top_k=5,
                    ef_search=40,
                ),
            ),
        ]
    finally:
        conn.close()

    llama_info: dict[str, Any] | None = None
    if not skip_llamaindex:
        print("5/5 Running Stage 5 (LlamaIndex PGVectorStore hybrid + Cross-Encoder)...")
        from pgvector_hybrid_rag_mcp.benchmark.llamaindex_variant import LlamaIndexHybridPipeline

        pipe = LlamaIndexHybridPipeline(
            settings=settings,
            embedder=embedder,
            reranker=reranker,
            embed_dim=len(chunk_embeddings[0]),
        )
        pipe.build(chunks, chunk_embeddings)
        stages.append(
            _evaluate_stage(
                "5. LlamaIndex Hybrid + Cross-Encoder",
                queries,
                lambda q: pipe.search(q["query"]),
            )
        )
        llama_info = {"row_count": pipe.row_count, "ingest_ms": round(pipe.ingest_ms, 2)}

    report: dict[str, Any] = {
        "corpus": {"chunk_count": len(chunks), "query_count": len(queries)},
        "models": {"embed": embed_model, "rerank": rerank_model},
        "timings_ms": {
            "embed_corpus": round(embed_ms, 2),
            "db_ingest": round(ingest_ms, 2),
        },
        "index_sizes_hnsw": sizes_hnsw,
        "llamaindex": llama_info,
        "explain": {
            "hnsw_default": explain_default,
            "hnsw_forced_index": explain_forced,
        },
        "stages": stages,
    }

    (results_dir / "benchmark_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (results_dir / "BENCHMARK.md").write_text(_render_markdown(report), encoding="utf-8")
    print("Benchmark complete -> results/BENCHMARK.md")
    return report
