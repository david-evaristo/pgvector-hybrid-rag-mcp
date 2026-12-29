import math

import pytest

from pgvector_hybrid_rag_mcp.benchmark.metrics import mrr_at_k, ndcg_at_k, percentile, recall_at_k


def test_perfect_hit_at_rank_1():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"a"}

    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)
    assert mrr_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)
    assert ndcg_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)


def test_single_hit_at_rank_3():
    retrieved = ["x", "y", "a", "z", "w"]
    relevant = {"a"}

    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)
    assert mrr_at_k(retrieved, relevant, k=5) == pytest.approx(1.0 / 3.0)
    expected_ndcg = (1.0 / math.log2(4)) / 1.0
    assert ndcg_at_k(retrieved, relevant, k=5) == pytest.approx(expected_ndcg)


def test_miss_outside_top_k():
    retrieved = ["x", "y", "z", "w", "v", "a"]
    relevant = {"a"}

    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(0.0)
    assert mrr_at_k(retrieved, relevant, k=5) == pytest.approx(0.0)
    assert ndcg_at_k(retrieved, relevant, k=5) == pytest.approx(0.0)


def test_multiple_relevant_partial_recall_and_ndcg():
    retrieved = ["x", "a", "y", "b", "z"]
    relevant = {"a", "b", "c"}

    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(2.0 / 3.0)
    assert mrr_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert ndcg_at_k(retrieved, relevant, k=5) == pytest.approx(dcg / idcg)


def test_empty_relevant_returns_zero():
    assert recall_at_k(["a", "b"], set(), k=5) == 0.0
    assert mrr_at_k(["a", "b"], set(), k=5) == 0.0
    assert ndcg_at_k(["a", "b"], set(), k=5) == 0.0


def test_percentile_linear_interpolation():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]

    assert percentile(values, 50) == pytest.approx(30.0)
    assert percentile(values, 95) == pytest.approx(48.0)
    assert percentile(values, 0) == pytest.approx(10.0)
    assert percentile(values, 100) == pytest.approx(50.0)
    assert percentile([], 50) == 0.0
