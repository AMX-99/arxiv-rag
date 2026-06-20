"""Retrieval evaluation metrics: Hit Rate @k, MRR @k, and wall-clock latency.

All functions work on lists of UIDs (strings) so they don't depend on
any specific retriever implementation.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregated evaluation results for a single retrieval strategy."""

    strategy: str
    hit_rate: float          # fraction of queries with ≥1 relevant doc in top-k
    mrr: float               # mean reciprocal rank across queries
    k: int                   # retrieval depth used during evaluation
    num_queries: int
    latency_p50_ms: float          # median retrieval latency
    latency_p95_ms: float          # 95th-percentile retrieval latency
    generation_latency_p50_ms: float = 0.0   # 0 if generation not measured
    generation_latency_p95_ms: float = 0.0

    def __str__(self) -> str:
        s = (
            f"{self.strategy:<32}"
            f"HR@{self.k}={self.hit_rate:.4f}  "
            f"MRR@{self.k}={self.mrr:.4f}  "
            f"p50={self.latency_p50_ms:.1f}ms  "
            f"p95={self.latency_p95_ms:.1f}ms"
        )
        if self.generation_latency_p50_ms:
            s += f"  gen_p50={self.generation_latency_p50_ms:.0f}ms"
        return s


# ── Per-query metric functions ────────────────────────────────────────────────

def _hit_rate_at_k(retrieved_uids: list[str], relevant_uids: frozenset[str]) -> float:
    """1.0 if any retrieved document is relevant, else 0.0."""
    return 1.0 if any(uid in relevant_uids for uid in retrieved_uids) else 0.0


def _reciprocal_rank_at_k(retrieved_uids: list[str], relevant_uids: frozenset[str]) -> float:
    """Reciprocal rank of the first relevant document; 0.0 if none found."""
    for rank, uid in enumerate(retrieved_uids, start=1):
        if uid in relevant_uids:
            return 1.0 / rank
    return 0.0


# ── Aggregated evaluator ──────────────────────────────────────────────────────

# Type alias: a retriever callable maps (query, k) → ordered list of chunk UIDs
RetrieverFn = Callable[[str, int], list[str]]

# Optional generator callable: (query, uids) → answer string (for e2e latency)
GeneratorFn = Callable[[str, list[str]], str]


def evaluate_retriever(
    retriever_fn: RetrieverFn,
    eval_queries: list[dict],  # type: ignore[type-arg]
    strategy_name: str,
    k: int = 10,
    generator_fn: GeneratorFn | None = None,
) -> RetrievalMetrics:
    """
    Compute Hit Rate @k, MRR @k, and wall-clock latency for *retriever_fn*.

    Args:
        retriever_fn: Callable that accepts ``(query: str, k: int)`` and
            returns a list of chunk UIDs ranked by relevance (best first).
        eval_queries: List of dicts, each with keys:
            * ``"query"`` (str) — the search string.
            * ``"relevant_uids"`` (list[str]) — ground-truth chunk UIDs.
        strategy_name: Human-readable label included in the returned metrics.
        k: Retrieval depth for metric computation (top-k truncation).
        generator_fn: Optional callable (query, uids) -> answer. When provided,
            generation latency is measured and included in the results.

    Returns:
        RetrievalMetrics with aggregated hit rate, MRR, and latency stats.
    """
    hit_rates: list[float] = []
    rr_scores: list[float] = []
    latencies_ms: list[float] = []
    gen_latencies_ms: list[float] = []

    for item in eval_queries:
        relevant = frozenset(item["relevant_uids"])

        t0 = time.perf_counter()
        retrieved = retriever_fn(item["query"], k)
        latencies_ms.append((time.perf_counter() - t0) * 1_000)

        hit_rates.append(_hit_rate_at_k(retrieved, relevant))
        rr_scores.append(_reciprocal_rank_at_k(retrieved, relevant))

        if generator_fn is not None:
            t1 = time.perf_counter()
            generator_fn(item["query"], retrieved[:3])
            gen_latencies_ms.append((time.perf_counter() - t1) * 1_000)

    latencies_ms.sort()
    n = len(latencies_ms)

    gen_p50 = gen_p95 = 0.0
    if gen_latencies_ms:
        gen_latencies_ms.sort()
        gen_p50 = gen_latencies_ms[int(n * 0.50)]
        gen_p95 = gen_latencies_ms[int(n * 0.95)]

    return RetrievalMetrics(
        strategy=strategy_name,
        hit_rate=statistics.mean(hit_rates),
        mrr=statistics.mean(rr_scores),
        k=k,
        num_queries=n,
        latency_p50_ms=latencies_ms[int(n * 0.50)],
        latency_p95_ms=latencies_ms[int(n * 0.95)],
        generation_latency_p50_ms=gen_p50,
        generation_latency_p95_ms=gen_p95,
    )
