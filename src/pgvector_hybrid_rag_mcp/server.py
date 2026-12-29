"""FastMCP server entrypoint for pgvector-hybrid-rag-mcp (stdio & streamable-http)."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Literal

from fastmcp import FastMCP

from pgvector_hybrid_rag_mcp.tools import (
    AppContext,
    run_rag_explain,
    run_rag_get_document,
    run_rag_ingest,
    run_rag_list_collections,
    run_rag_search,
    run_rag_status,
)


def create_server(ctx: AppContext | None = None) -> FastMCP:
    """Create and configure the FastMCP server with all 6 RAG tools."""
    app_ctx = ctx or AppContext.from_settings()
    mcp = FastMCP("pgvector-hybrid-rag-mcp")

    @mcp.tool()
    def rag_search(
        query: str,
        collection: str | None = None,
        mode: Literal["hybrid", "vector", "lexical"] = "hybrid",
        top_k: int = 5,
        rerank: bool = False,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
        tags: list[str] | None = None,
        frontmatter: dict[str, Any] | None = None,
        ef_search: int = 40,
    ) -> dict[str, object]:
        """Search indexed Markdown collections with hybrid RRF, pgvector HNSW, or FTS+trigram."""
        return run_rag_search(
            app_ctx,
            query=query,
            collection=collection,
            mode=mode,
            top_k=top_k,
            rerank=rerank,
            folder=folder,
            exclude_folders=exclude_folders,
            tags=tags,
            frontmatter=frontmatter,
            ef_search=ef_search,
        )

    @mcp.tool()
    def rag_get_document(
        rel_path: str,
        collection: str | None = None,
        max_chars: int = 12_000,
    ) -> dict[str, object]:
        """Read a full Markdown document safely within a configured collection root."""
        return run_rag_get_document(
            app_ctx,
            rel_path=rel_path,
            collection=collection,
            max_chars=max_chars,
        )

    @mcp.tool()
    def rag_list_collections() -> dict[str, object]:
        """List configured collections and live PostgreSQL document/chunk counts."""
        return run_rag_list_collections(app_ctx)

    @mcp.tool()
    def rag_status(collection: str | None = None) -> dict[str, object]:
        """Report PostgreSQL/pgvector health, index sizes, and collection counts."""
        return run_rag_status(app_ctx, collection=collection)

    @mcp.tool()
    def rag_ingest(
        collection: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, object]:
        """Incrementally sync a pre-configured collection using SHA-256 hashing."""
        return run_rag_ingest(app_ctx, collection=collection, dry_run=dry_run)

    @mcp.tool()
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
        prog="pgvector-hybrid-rag-mcp",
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
