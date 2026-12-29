import pytest

from pgvector_hybrid_rag_mcp.core.rrf import rrf_fuse


def test_single_list_uses_one_over_k_plus_rank():
    fused = rrf_fuse([["a", "b", "c"]], k=60, top_n=5)

    assert [cid for cid, _ in fused] == ["a", "b", "c"]
    assert fused[0][1] == pytest.approx(1.0 / 61.0)
    assert fused[1][1] == pytest.approx(1.0 / 62.0)
    assert fused[2][1] == pytest.approx(1.0 / 63.0)


def test_boosts_item_appearing_in_multiple_lists():
    lexical = ["a", "b", "c"]
    vector = ["d", "b", "e"]

    fused = rrf_fuse([lexical, vector], k=60, top_n=5)

    assert fused[0][0] == "b"
    assert fused[0][1] == pytest.approx(1.0 / 62.0 + 1.0 / 62.0)


def test_deterministic_tie_break_by_chunk_id_ascending():
    fused = rrf_fuse([["z-doc"], ["a-doc"]], k=60, top_n=5)

    assert [cid for cid, _ in fused] == ["a-doc", "z-doc"]
    assert fused[0][1] == pytest.approx(fused[1][1])


def test_respects_top_n_and_deduplicates_within_single_list():
    fused = rrf_fuse([["a", "a", "b", "c"]], k=60, top_n=2)

    assert len(fused) == 2
    assert fused[0][0] == "a"
    assert fused[0][1] == pytest.approx(1.0 / 61.0)
    assert fused[1][0] == "b"
    assert fused[1][1] == pytest.approx(1.0 / 62.0)
