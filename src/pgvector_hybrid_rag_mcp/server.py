"""FastMCP server entrypoint for pgvector-hybrid-rag-mcp (stdio & streamable-http)."""

from __future__ import annotations

import argparse
import logging
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Any, Literal

from fastmcp import FastMCP
from mcp.types import Icon, ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from pgvector_hybrid_rag_mcp.tools import (
    AppContext,
    run_rag_explain,
    run_rag_get_document,
    run_rag_ingest,
    run_rag_list_collections,
    run_rag_search,
    run_rag_status,
)

_PACKAGE_NAME = "pgvector-hybrid-rag-mcp"
_FALLBACK_VERSION = "0.2.1"
_WEBSITE_URL = "https://github.com/david-evaristo/pgvector-hybrid-rag-mcp"
_ICON_URL = (
    "https://raw.githubusercontent.com/david-evaristo/"
    "pgvector-hybrid-rag-mcp/main/docs/assets/logo-96.png"
)
_SERVER_INSTRUCTIONS = (
    "Persistent, incremental, multilingual (PT-BR/EN) multi-format hybrid RAG server backed by "
    "PostgreSQL + pgvector (HNSW), weighted tsvector/unaccent (A/B + identifier splitting) + "
    "pg_trgm, RRF (k=60), and optional CPU ONNX cross-encoder reranking. Indexes Markdown, "
    "configs/text, SQL, PDF (optional [pdf] extra), and source code based on per-collection "
    "include_extensions. Use rag_list_collections to discover configured collections, "
    "rag_status to verify database health and index sizes, rag_search to run "
    "hybrid/vector/lexical retrieval across one, several (collections=[...]), or all "
    "(collection='all') collections with optional folder/tag/frontmatter filters and rerank, "
    "rag_get_document to safely read documents returned by search, rag_ingest to "
    "incrementally sync one or all (collection='all') pre-configured collections (supports "
    "dry_run), and rag_explain to inspect rollback-safe EXPLAIN (ANALYZE, BUFFERS) plans. "
    "If PostgreSQL is unreachable, ask the user to start the container via "
    "'pgvector-rag db up' and verify RAG_PGDSN / RAG_PGHOST / RAG_PGPORT settings."
)


def _get_version() -> str:
    try:
        return package_version(_PACKAGE_NAME)
    except PackageNotFoundError:
        return _FALLBACK_VERSION


def create_server(ctx: AppContext | None = None) -> FastMCP:
    """Create and configure the FastMCP server with metadata, /health, and all 6 RAG tools."""
    app_ctx = ctx or AppContext.from_settings()
    mcp = FastMCP(
        name=_PACKAGE_NAME,
        version=_get_version(),
        website_url=_WEBSITE_URL,
        icons=[Icon(src=_ICON_URL, mime_type="image/png", sizes=["96x96"])],
        instructions=_SERVER_INSTRUCTIONS,
        mask_error_details=True,
    )

    @mcp.custom_route("/health", methods=["GET"])
    async def _health(_request: Request) -> Response:
        return JSONResponse({"status": "ok", "service": _PACKAGE_NAME})

    _READ_ONLY_ANNOTATIONS = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )
    _INGEST_ANNOTATIONS = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )

    @mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
    def rag_search(
        query: str,
        collection: str | None = None,
        collections: list[str] | None = None,
        mode: Literal["hybrid", "vector", "lexical"] = "hybrid",
        top_k: int = 5,
        rerank: bool = False,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
        tags: list[str] | None = None,
        frontmatter: dict[str, Any] | None = None,
        ef_search: int = 40,
    ) -> dict[str, object]:
        """Search one, multiple, or all ('all') collections with RRF, HNSW, or FTS+trigram."""
        return run_rag_search(
            app_ctx,
            query=query,
            collection=collection,
            collections=collections,
            mode=mode,
            top_k=top_k,
            rerank=rerank,
            folder=folder,
            exclude_folders=exclude_folders,
            tags=tags,
            frontmatter=frontmatter,
            ef_search=ef_search,
        )

    @mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
    def rag_get_document(
        rel_path: str,
        collection: str | None = None,
        max_chars: int = 12_000,
    ) -> dict[str, object]:
        """Read a document (Markdown, config/text, code, or PDF) safely within a collection."""
        return run_rag_get_document(
            app_ctx,
            rel_path=rel_path,
            collection=collection,
            max_chars=max_chars,
        )

    @mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
    def rag_list_collections() -> dict[str, object]:
        """List configured collections and live PostgreSQL document/chunk counts."""
        return run_rag_list_collections(app_ctx)

    @mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
    def rag_status(collection: str | None = None) -> dict[str, object]:
        """Report PostgreSQL/pgvector health, index sizes, and collection counts."""
        return run_rag_status(app_ctx, collection=collection)

    @mcp.tool(annotations=_INGEST_ANNOTATIONS)
    def rag_ingest(
        collection: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, object]:
        """Incrementally sync one or all ('all') pre-configured collections using SHA-256."""
        return run_rag_ingest(app_ctx, collection=collection, dry_run=dry_run)

    @mcp.tool(annotations=_READ_ONLY_ANNOTATIONS)
    def rag_explain(
        query: str,
        collection: str | None = None,
        mode: Literal["vector", "lexical"] = "vector",
        ef_search: int = 40,
        force_index: bool = False,
    ) -> dict[str, object]:
        """Run EXPLAIN (ANALYZE, BUFFERS) safely inside a rolled-back transaction."""
        return run_rag_explain(
            app_ctx,
            query=query,
            collection=collection,
            mode=mode,
            ef_search=ef_search,
            force_index=force_index,
        )

    return mcp


def main(argv: list[str] | None = None) -> None:
    # MCP stdio strictly reserves stdout for JSON-RPC messages.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    parser = argparse.ArgumentParser(
        prog=_PACKAGE_NAME,
        description="Run the pgvector-hybrid-rag-mcp FastMCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (streamable-http only).")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (streamable-http only).")
    args = parser.parse_args(argv)

    server = create_server()
    if args.transport == "stdio":
        server.run(transport="stdio", show_banner=False)
    else:
        server.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
