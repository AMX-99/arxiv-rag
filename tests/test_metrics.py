"""Unit tests for retrieval evaluation metrics."""
from __future__ import annotations

import pytest

from src.evaluation.metrics import (
    RetrievalMetrics,
    _hit_rate_at_k,
    _reciprocal_rank_at_k,
    evaluate_retriever,
)


# ── _hit_rate_at_k ────────────────────────────────────────────────────────────

def test_hit_rate_match_first_position() -> None:
    assert _hit_rate_at_k(["a", "b", "c"], frozenset(["a"])) == 1.0


def test_hit_rate_match_last_position() -> None:
    assert _hit_rate_at_k(["a", "b", "c"], frozenset(["c"])) == 1.0


def test_hit_rate_no_match() -> None:
    assert _hit_rate_at_k(["a", "b", "c"], frozenset(["z"])) == 0.0


def test_hit_rate_empty_retrieved() -> None:
    assert _hit_rate_at_k([], frozenset(["a"])) == 0.0


def test_hit_rate_multiple_relevant() -> None:
    assert _hit_rate_at_k(["a", "b"], frozenset(["b", "c"])) == 1.0


# ── _reciprocal_rank_at_k ─────────────────────────────────────────────────────

def test_rr_rank_1() -> None:
    assert _reciprocal_rank_at_k(["a", "b", "c"], frozenset(["a"])) == pytest.approx(1.0)


def test_rr_rank_2() -> None:
    assert _reciprocal_rank_at_k(["a", "b", "c"], frozenset(["b"])) == pytest.approx(0.5)


def test_rr_rank_3() -> None:
    assert _reciprocal_rank_at_k(["a", "b", "c"], frozenset(["c"])) == pytest.approx(1 / 3)


def test_rr_no_match() -> None:
    assert _reciprocal_rank_at_k(["a", "b", "c"], frozenset(["z"])) == 0.0


def test_rr_returns_first_relevant_rank() -> None:
    # "b" is at rank 2, "c" at rank 3 — RR should be based on rank 2
    assert _reciprocal_rank_at_k(["a", "b", "c"], frozenset(["b", "c"])) == pytest.approx(0.5)


# ── evaluate_retriever ────────────────────────────────────────────────────────

def test_perfect_retriever_scores_one() -> None:
    def perfect(query: str, k: int) -> list[str]:
        return ["doc_0__0"]

    queries = [{"query": "anything", "relevant_uids": ["doc_0__0"]}]
    m = evaluate_retriever(perfect, queries, "perfect", k=5)
    assert m.hit_rate == pytest.approx(1.0)
    assert m.mrr == pytest.approx(1.0)


def test_zero_retriever_scores_zero() -> None:
    def miss(query: str, k: int) -> list[str]:
        return ["wrong__0"]

    queries = [{"query": "anything", "relevant_uids": ["doc_0__0"]}]
    m = evaluate_retriever(miss, queries, "miss", k=5)
    assert m.hit_rate == pytest.approx(0.0)
    assert m.mrr == pytest.approx(0.0)


def test_evaluate_returns_correct_strategy_name() -> None:
    def dummy(query: str, k: int) -> list[str]:
        return []

    queries = [{"query": "q", "relevant_uids": ["x"]}]
    m = evaluate_retriever(dummy, queries, "my_strategy", k=5)
    assert m.strategy == "my_strategy"


def test_evaluate_num_queries_is_correct() -> None:
    def dummy(query: str, k: int) -> list[str]:
        return []

    queries = [{"query": f"q{i}", "relevant_uids": [f"doc_{i}"]} for i in range(7)]
    m = evaluate_retriever(dummy, queries, "dummy", k=5)
    assert m.num_queries == 7


def test_latency_fields_are_positive(sample_chunks: list) -> None:  # noqa: ARG001
    def dummy(query: str, k: int) -> list[str]:
        return []

    queries = [{"query": "q", "relevant_uids": ["x"]} for _ in range(10)]
    m = evaluate_retriever(dummy, queries, "dummy", k=5)
    assert m.latency_p50_ms > 0
    assert m.latency_p95_ms >= m.latency_p50_ms


def test_partial_hit_rate() -> None:
    """Half the queries match → hit rate = 0.5."""
    calls = 0

    def alternating(query: str, k: int) -> list[str]:
        nonlocal calls
        calls += 1
        return ["hit__0"] if calls % 2 == 1 else ["miss__0"]

    queries = [{"query": "q", "relevant_uids": ["hit__0"]} for _ in range(4)]
    m = evaluate_retriever(alternating, queries, "alternating", k=5)
    assert m.hit_rate == pytest.approx(0.5)
