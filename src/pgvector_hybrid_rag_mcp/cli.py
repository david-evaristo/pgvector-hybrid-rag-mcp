"""CLI entrypoint (`pgvector-rag`) for ingest, search, status, explain, and benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from pgvector_hybrid_rag_mcp.config import Settings, load_collections, resolve_collection_name
from pgvector_hybrid_rag_mcp.core.ingestor import sync_collection
from pgvector_hybrid_rag_mcp.db.connection import connect
from pgvector_hybrid_rag_mcp.db.container import db_down, db_psql, db_status, db_up
from pgvector_hybrid_rag_mcp.tools import (
    AppContext,
    run_rag_explain,
    run_rag_list_collections,
    run_rag_search,
    run_rag_status,
)


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.batch_size:
        settings.batch_size = args.batch_size
    ctx = AppContext.from_settings(settings)

    collections, default_name = load_collections(settings)
    is_all = bool(args.all or (args.collection and args.collection.strip().lower() in {"all", "*"}))
    if is_all:
        targets = sorted(collections)
        if not targets:
            print("Error: no collections configured.", file=sys.stderr)
            return 1
    else:
        col_name = resolve_collection_name(args.collection, collections, default_name)
        if col_name not in collections:
            print(f"Error: collection {col_name!r} is not configured.", file=sys.stderr)
            return 1
        targets = [col_name]

    reports: list[dict[str, object]] = []
    totals = {
        "added": 0,
        "updated": 0,
        "unchanged": 0,
        "deleted": 0,
        "chunks_written": 0,
        "skipped_excluded": 0,
        "skipped_oversized": 0,
        "skipped_sensitive": 0,
        "elapsed_ms": 0.0,
    }

    conn = connect(settings)
    try:
        for col_name in targets:
            col_cfg = collections[col_name]

            def progress(done: int, total: int, chunks: int, _name: str = col_name) -> None:
                print(
                    f"  [ingest:{_name}] {done}/{total} files ({chunks} chunks written)",
                    file=sys.stderr,
                )

            report = sync_collection(
                conn=conn,
                collection_cfg=col_cfg,
                embedder_factory=ctx.models.get_embedder,
                batch_size=settings.batch_size,
                dry_run=args.dry_run,
                rebuild=args.rebuild,
                progress_cb=progress if not args.json else None,
            )
            reports.append(report.to_dict())
            totals["added"] += report.added
            totals["updated"] += report.updated
            totals["unchanged"] += report.unchanged
            totals["deleted"] += report.deleted
            totals["chunks_written"] += report.chunks_written
            totals["skipped_excluded"] += report.skipped_excluded
            totals["skipped_oversized"] += report.skipped_oversized
            totals["skipped_sensitive"] += report.skipped_sensitive
            totals["elapsed_ms"] += report.elapsed_ms

            if not args.json:
                mode = "DRY-RUN" if report.dry_run else ("REBUILD" if report.rebuilt else "SYNC")
                print(
                    f"[{mode}] collection={report.collection} "
                    f"added={report.added} updated={report.updated} unchanged={report.unchanged} "
                    f"deleted={report.deleted} chunks={report.chunks_written} "
                    f"excluded={report.skipped_excluded} oversized={report.skipped_oversized} "
                    f"sensitive={report.skipped_sensitive} elapsed={report.elapsed_ms:.1f}ms"
                )
    finally:
        conn.close()

    if args.json:
        if len(reports) == 1 and not is_all:
            _print_json(reports[0])
        else:
            totals["elapsed_ms"] = round(totals["elapsed_ms"], 2)
            _print_json(
                {
                    "collection": "all",
                    "dry_run": args.dry_run,
                    "rebuilt": args.rebuild,
                    "collections": reports,
                    "totals": totals,
                }
            )
    elif len(reports) > 1:
        print(
            f"[TOTAL] collections={len(reports)} "
            f"added={totals['added']} updated={totals['updated']} "
            f"unchanged={totals['unchanged']} deleted={totals['deleted']} "
            f"chunks={totals['chunks_written']} excluded={totals['skipped_excluded']} "
            f"oversized={totals['skipped_oversized']} sensitive={totals['skipped_sensitive']} "
            f"elapsed={totals['elapsed_ms']:.1f}ms"
        )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    ctx = AppContext.from_settings()
    fm: dict[str, Any] | None = json.loads(args.frontmatter) if args.frontmatter else None
    col_list: list[str] | None = None
    if args.collections:
        col_list = [
            item.strip()
            for raw in args.collections
            for item in raw.split(",")
            if item.strip()
        ]
    result = run_rag_search(
        ctx,
        query=args.query,
        collection=args.collection,
        collections=col_list,
        mode=args.mode,
        top_k=args.top_k,
        rerank=args.rerank,
        folder=args.folder,
        exclude_folders=args.exclude_folder,
        tags=args.tag,
        frontmatter=fm,
        ef_search=args.ef_search,
    )
    if args.json:
        _print_json(result)
        return 0

    cols_label = result["collection"]
    target_cols = result.get("collections")
    is_multi = isinstance(target_cols, list) and len(target_cols) > 1
    print(
        f"Collection: {cols_label} | Mode: {result['mode']} | "
        f"SQL: {result['sql_ms']} ms | Rerank: {result['rerank_ms']} ms | "
        f"Hits: {result['count']}"
    )
    hits = result["hits"]
    if not isinstance(hits, list):
        raise RuntimeError("Unexpected search response format: 'hits' is not a list")
    for idx, hit in enumerate(hits, start=1):
        col_prefix = f"[{hit['collection']}] " if is_multi and hit.get("collection") else ""
        print(
            f"\n[{idx}] score={hit['score']:.4f} | {col_prefix}{hit['rel_path']} "
            f"({hit['heading_path']})"
        )
        snippet = str(hit["content"]).replace("\n", " ")[:240]
        print(f"    {snippet}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    ctx = AppContext.from_settings()
    result = run_rag_status(ctx, collection=args.collection)
    if args.json:
        _print_json(result)
        return 0

    print(
        f"PostgreSQL {result['host']}:{result['port']}/{result['database']} "
        f"| pgvector={result['pgvector_version']}"
    )
    collections = result["collections"]
    if not isinstance(collections, list):
        raise RuntimeError("Unexpected status response format: 'collections' is not a list")
    for col in collections:
        print(
            f"  - {col['name']}: docs={col['doc_count']} chunks={col['chunk_count']} "
            f"fts={col['fts_config']} model={col['embed_model']} ({col['embed_dim']}d)"
        )
    sizes = result["relation_sizes"]
    if not isinstance(sizes, dict):
        raise RuntimeError("Unexpected status response format: 'relation_sizes' is not a dict")
    if sizes:
        print("Relation sizes:")
        for rel, info in sizes.items():
            print(f"  - {rel}: {info['pretty']}")
    return 0


def _cmd_collections(args: argparse.Namespace) -> int:
    ctx = AppContext.from_settings()
    result = run_rag_list_collections(ctx)
    if args.json:
        _print_json(result)
        return 0

    print(f"Default collection: {result['default_collection']}")
    cols = result["collections"]
    if not isinstance(cols, list):
        raise RuntimeError("Unexpected collections response format: 'collections' is not a list")
    for col in cols:
        flag = "*" if col["is_default"] else " "
        print(
            f" {flag} {col['name']} | configured={col['configured']} indexed={col['indexed']} "
            f"docs={col['doc_count']} chunks={col['chunk_count']} fts={col['fts_config']}"
        )
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    ctx = AppContext.from_settings()
    result = run_rag_explain(
        ctx,
        query=args.query,
        collection=args.collection,
        mode=args.mode,
        ef_search=args.ef_search,
        force_index=args.force_index,
        top_k=args.top_k,
    )
    if args.json:
        _print_json(result)
        return 0

    print(
        f"EXPLAIN (ANALYZE, BUFFERS) | collection={result['collection']} "
        f"mode={result['mode']} ef_search={result['ef_search']} force_index={result['force_index']}"
    )
    plan = result["plan"]
    if not isinstance(plan, list):
        raise RuntimeError("Unexpected explain response format: 'plan' is not a list")
    for line in plan:
        print(line)
    return 0


def _cmd_db_up(args: argparse.Namespace) -> int:
    settings = Settings()
    result = db_up(
        settings,
        runtime=args.runtime,
        bench=args.bench,
        timeout_s=args.timeout,
    )
    if args.json:
        _print_json(result)
        return 0
    label = "benchmark" if result["bench"] else "persistent"
    print(
        f"[{result['action']}] {label} container={result['container']} "
        f"runtime={result['runtime']} endpoint={result['host']}:{result['port']}"
    )
    return 0


def _cmd_db_down(args: argparse.Namespace) -> int:
    settings = Settings()
    result = db_down(
        settings,
        runtime=args.runtime,
        bench=args.bench,
    )
    if args.json:
        _print_json(result)
        return 0
    label = "benchmark" if result["bench"] else "persistent"
    extra = f" (volume {result['volume']} preserved)" if result.get("volume") else ""
    print(
        f"[{result['action']}] {label} container={result['container']} "
        f"runtime={result['runtime']} state={result['state']}{extra}"
    )
    return 0


def _cmd_db_status(args: argparse.Namespace) -> int:
    settings = Settings()
    result = db_status(
        settings,
        runtime=args.runtime,
        bench=args.bench,
    )
    if args.json:
        _print_json(result)
        return 0
    print(f"Runtime: {result['runtime']}")
    if "persistent" in result:
        p = result["persistent"]
        print(
            f"Persistent DB: {p['container']} | state={p['state']} | "
            f"{p['host']}:{p['port']}/{p['database']} | volume={p['volume']}"
        )
    if "bench" in result:
        b = result["bench"]
        print(
            f"Ephemeral Bench DB: {b['container']} | state={b['state']} | "
            f"{b['host']}:{b['port']}/{b['database']}"
        )
    return 0


def _cmd_db_psql(args: argparse.Namespace) -> int:
    settings = Settings()
    return db_psql(
        settings,
        runtime=args.runtime,
        bench=args.bench,
        psql_args=args.psql_args,
    )


def _cmd_bench(args: argparse.Namespace) -> int:
    from pgvector_hybrid_rag_mcp.benchmark.runner import run_benchmark

    run_benchmark(skip_llamaindex=args.skip_llamaindex, allow_remote=args.allow_remote)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgvector-rag",
        description=(
            "Manage incremental multi-format collections, local DB container, "
            "hybrid search, and benchmarks."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser(
        "ingest", help="Incrementally sync one or all configured collections."
    )
    p_ingest.add_argument("--collection", default=None)
    p_ingest.add_argument("--all", action="store_true", help="Sync all configured collections.")
    p_ingest.add_argument("--dry-run", action="store_true")
    p_ingest.add_argument("--rebuild", action="store_true")
    p_ingest.add_argument("--batch-size", type=int, default=None)
    p_ingest.add_argument("--json", action="store_true")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_search = sub.add_parser("search", help="Search one, multiple, or all collections.")
    p_search.add_argument("query")
    p_search.add_argument("--collection", default=None)
    p_search.add_argument(
        "--collections",
        action="append",
        default=None,
        help="Repeatable or comma-separated collection names to search together.",
    )
    p_search.add_argument("--mode", choices=["hybrid", "vector", "lexical"], default="hybrid")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--rerank", action="store_true")
    p_search.add_argument("--folder", default=None)
    p_search.add_argument("--exclude-folder", action="append", default=None)
    p_search.add_argument("--tag", action="append", default=None)
    p_search.add_argument("--frontmatter", default=None, help="JSON filter object.")
    p_search.add_argument("--ef-search", type=int, default=40)
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=_cmd_search)

    p_status = sub.add_parser("status", help="Show PostgreSQL/pgvector health and index sizes.")
    p_status.add_argument("--collection", default=None)
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)

    p_cols = sub.add_parser("collections", help="List configured and indexed collections.")
    p_cols.add_argument("--json", action="store_true")
    p_cols.set_defaults(func=_cmd_collections)

    p_exp = sub.add_parser("explain", help="Run rollback-safe EXPLAIN (ANALYZE, BUFFERS).")
    p_exp.add_argument("query")
    p_exp.add_argument("--collection", default=None)
    p_exp.add_argument("--mode", choices=["vector", "lexical"], default="vector")
    p_exp.add_argument("--ef-search", type=int, default=40)
    p_exp.add_argument("--force-index", action="store_true")
    p_exp.add_argument("--top-k", type=int, default=5)
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_explain)

    p_db = sub.add_parser(
        "db", help="Manage the local PostgreSQL + pgvector container (Podman/Docker)."
    )
    db_sub = p_db.add_subparsers(dest="db_command", required=True)

    p_db_up = db_sub.add_parser(
        "up",
        aliases=["start"],
        help="Create or start the PostgreSQL + pgvector container.",
    )
    p_db_up.add_argument("--runtime", choices=["podman", "docker"], default=None)
    p_db_up.add_argument("--bench", action="store_true", help="Use ephemeral benchmark DB (--rm).")
    p_db_up.add_argument("--timeout", type=int, default=60, help="Readiness timeout in seconds.")
    p_db_up.add_argument("--json", action="store_true")
    p_db_up.set_defaults(func=_cmd_db_up)

    p_db_down = db_sub.add_parser(
        "down",
        aliases=["stop"],
        help="Stop the PostgreSQL + pgvector container (preserving persistent volume).",
    )
    p_db_down.add_argument("--runtime", choices=["podman", "docker"], default=None)
    p_db_down.add_argument("--bench", action="store_true", help="Stop ephemeral benchmark DB.")
    p_db_down.add_argument("--json", action="store_true")
    p_db_down.set_defaults(func=_cmd_db_down)

    p_db_status = db_sub.add_parser("status", help="Show container status.")
    p_db_status.add_argument("--runtime", choices=["podman", "docker"], default=None)
    p_db_status.add_argument("--bench", action="store_true", help="Show only benchmark DB status.")
    p_db_status.add_argument("--json", action="store_true")
    p_db_status.set_defaults(func=_cmd_db_status)

    p_db_psql = db_sub.add_parser(
        "psql", help="Open psql inside the running PostgreSQL container."
    )
    p_db_psql.add_argument("--runtime", choices=["podman", "docker"], default=None)
    p_db_psql.add_argument(
        "--bench", action="store_true", help="Connect to ephemeral benchmark DB."
    )
    p_db_psql.add_argument(
        "psql_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to psql (prefix with --).",
    )
    p_db_psql.set_defaults(func=_cmd_db_psql)

    p_bench = sub.add_parser("bench", help="Run the 5-stage comparative retrieval benchmark.")
    p_bench.add_argument("--skip-llamaindex", action="store_true")
    p_bench.add_argument(
        "--allow-remote",
        action="store_true",
        help=(
            "Allow running the benchmark against a configured remote PostgreSQL endpoint "
            "(default: isolated local loopback port 5433)."
        ),
    )
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code = args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    raise SystemExit(code)


if __name__ == "__main__":
    main()
