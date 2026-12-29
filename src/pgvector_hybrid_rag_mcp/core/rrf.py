"""Deterministic Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict


def rrf_fuse(
    rankings: list[list[str]],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists using score(id) = sum(1 / (k + rank)).

    Deduplicates repeated IDs within a single ranking list (preserving best rank)
    and breaks score ties deterministically by ascending chunk_id.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranked_list in rankings:
        seen: set[str] = set()
        rank = 0
        for chunk_id in ranked_list:
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            rank += 1
            scores[chunk_id] += 1.0 / (k + rank)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_n]
