"""Lazy CPU ONNX embedding and cross-encoder wrappers using fastembed (no PyTorch)."""

from __future__ import annotations

from pathlib import Path

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from pgvector_hybrid_rag_mcp.config import DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL


class LocalEmbedder:
    """Thin wrapper around fastembed ONNX TextEmbedding."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        resolved_cache = (
            str(Path(cache_dir).expanduser())
            if cache_dir is not None
            else str(Path.home() / ".cache" / "pgvector-hybrid-rag-mcp" / "fastembed")
        )
        Path(resolved_cache).mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=model_name, cache_dir=resolved_cache)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors = list(self._model.passage_embed(texts, batch_size=batch_size))
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        vectors = list(self._model.query_embed(query))
        return vectors[0].tolist()


class LocalReranker:
    """Thin wrapper around fastembed ONNX TextCrossEncoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        resolved_cache = (
            str(Path(cache_dir).expanduser())
            if cache_dir is not None
            else str(Path.home() / ".cache" / "pgvector-hybrid-rag-mcp" / "fastembed")
        )
        Path(resolved_cache).mkdir(parents=True, exist_ok=True)
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=resolved_cache)

    def rerank(
        self,
        query: str,
        documents: list[tuple[str, str]],
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Score (chunk_id, text) candidates and return top_k sorted deterministically."""
        if not documents:
            return []
        texts = [doc_text for _, doc_text in documents]
        scores = [float(score) for score in self._model.rerank(query, texts)]
        paired = [(doc_id, score) for (doc_id, _), score in zip(documents, scores, strict=True)]
        paired.sort(key=lambda item: (-item[1], item[0]))
        return paired[:top_k]


class ModelRegistry:
    """Process-level lazy loader so MCP startup never loads ONNX models eagerly."""

    def __init__(
        self,
        embed_model: str = DEFAULT_EMBED_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.cache_dir = cache_dir
        self._embedder: LocalEmbedder | None = None
        self._reranker: LocalReranker | None = None

    @property
    def embedder_loaded(self) -> bool:
        return self._embedder is not None

    @property
    def reranker_loaded(self) -> bool:
        return self._reranker is not None

    def get_embedder(self) -> LocalEmbedder:
        if self._embedder is None:
            self._embedder = LocalEmbedder(
                model_name=self.embed_model,
                cache_dir=self.cache_dir,
            )
        return self._embedder

    def get_reranker(self) -> LocalReranker:
        if self._reranker is None:
            self._reranker = LocalReranker(
                model_name=self.rerank_model,
                cache_dir=self.cache_dir,
            )
        return self._reranker
