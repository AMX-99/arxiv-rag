"""Evaluation harness — runs all retrieval strategies and prints a comparison table.

Strategies:
1. Dense only (base embedder)
2. BM25 only
3. Dense (fine-tuned, if checkpoint exists)
4. Hybrid: dense + bm25 via RRF
5. Hybrid + cross-encoder reranker

# TODO: add NDCG metric at some point
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger
from rich.console import Console
from rich.table import Table

from src.config import Settings, get_settings
from src.embedder.model import Embedder
from src.generation.generator import Generator
from src.evaluation.metrics import RetrievalMetrics, evaluate_retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import BM25Retriever

console = Console()


def load_eval_queries(path: Path) -> list[dict]:  # type: ignore[type-arg]
    """Load evaluation queries from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Eval file not found: {path}")
    queries: list[dict] = []  # type: ignore[type-arg]
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    logger.info("Loaded {:,} evaluation queries from {}.", len(queries), path)
    return queries


def run_evaluation(
    eval_path: Path,
    k: int = 10,
    settings: Settings | None = None,
) -> list[RetrievalMetrics]:
    """
    Run all retrieval strategies against the evaluation set.

    Args:
        eval_path: Path to JSONL evaluation file.
        k: Retrieval depth for Hit Rate and MRR computation.
        settings: Optional Settings override.

    Returns:
        List of RetrievalMetrics, one per strategy, in the order listed above.
    """
    cfg = settings or get_settings()
    eval_queries = load_eval_queries(eval_path)
    results: list[RetrievalMetrics] = []

    # ── Initialise components ─────────────────────────────────────────────────
    base_embedder = Embedder(settings=cfg)
    dense_retriever = DenseRetriever(embedder=base_embedder, settings=cfg)
    bm25_retriever = BM25Retriever(settings=cfg)
    reranker = CrossEncoderReranker(settings=cfg)

    # Fine-tuned embedder is optional; skip gracefully if absent
    finetuned_dense: DenseRetriever | None = None
    if cfg.finetune_output_dir.exists():
        ft_embedder = Embedder(model_name=str(cfg.finetune_output_dir), settings=cfg)
        finetuned_dense = DenseRetriever(embedder=ft_embedder, settings=cfg)
    else:
        logger.warning(
            "Fine-tuned model not found at '{}'; skipping that strategy.",
            cfg.finetune_output_dir,
        )

    # ── Strategy 1: Dense (base) ──────────────────────────────────────────────
    def _dense_base(query: str, k: int) -> list[str]:
        return [c.uid for c in dense_retriever.retrieve(query, top_k=k)]

    results.append(evaluate_retriever(_dense_base, eval_queries, "Dense (base)", k))

    # ── Strategy 2: BM25 ─────────────────────────────────────────────────────
    def _bm25(query: str, k: int) -> list[str]:
        return [c.uid for c in bm25_retriever.retrieve(query, top_k=k)]

    results.append(evaluate_retriever(_bm25, eval_queries, "BM25 only", k))

    # ── Strategy 3: Dense (fine-tuned) ───────────────────────────────────────
    if finetuned_dense is not None:
        def _dense_ft(query: str, k: int) -> list[str]:
            return [c.uid for c in finetuned_dense.retrieve(query, top_k=k)]  # type: ignore[union-attr]

        results.append(evaluate_retriever(_dense_ft, eval_queries, "Dense (fine-tuned)", k))

    # ── Strategy 4: Hybrid + RRF ──────────────────────────────────────────────
    def _hybrid(query: str, k: int) -> list[str]:
        dense = dense_retriever.retrieve(query, top_k=cfg.dense_top_k)
        sparse = bm25_retriever.retrieve(query, top_k=cfg.sparse_top_k)
        fused = reciprocal_rank_fusion(dense, sparse, k=cfg.rrf_k)
        return [c.uid for c in fused[:k]]

    results.append(evaluate_retriever(_hybrid, eval_queries, "Hybrid + RRF", k))

    # ── Strategy 5: Hybrid + RRF + Rerank ────────────────────────────────────
    def _hybrid_rerank(query: str, k: int) -> list[str]:
        dense = dense_retriever.retrieve(query, top_k=cfg.dense_top_k)
        sparse = bm25_retriever.retrieve(query, top_k=cfg.sparse_top_k)
        fused = reciprocal_rank_fusion(dense, sparse, k=cfg.rrf_k)
        reranked = reranker.rerank(query, fused, top_k=k)
        return [c.uid for c in reranked]

    results.append(evaluate_retriever(_hybrid_rerank, eval_queries, "Hybrid + RRF + Rerank", k))

    # ── Strategy 6: Full pipeline + generation (e2e latency) ─────────────────
    if cfg.llm_api_key:
        generator = Generator(settings=cfg)

        def _generate(query: str, uids: list[str]) -> str:  # noqa: ARG001
            # uids are passed but we need the actual chunks — use fused results
            # this is a proxy: we re-retrieve to get text (latency only, not quality)
            dense_r = dense_retriever.retrieve(query, top_k=3)
            return generator.generate(query, dense_r)

        def _hybrid_rerank_generate(query: str, k: int) -> list[str]:
            dense_r = dense_retriever.retrieve(query, top_k=cfg.dense_top_k)
            sparse_r = bm25_retriever.retrieve(query, top_k=cfg.sparse_top_k)
            fused = reciprocal_rank_fusion(dense_r, sparse_r, k=cfg.rrf_k)
            reranked = reranker.rerank(query, fused, top_k=k)
            return [c.uid for c in reranked]

        results.append(
            evaluate_retriever(
                _hybrid_rerank_generate,
                eval_queries,
                "Hybrid + RRF + Rerank + Generate",
                k,
                generator_fn=_generate,
            )
        )
    else:
        logger.warning("LLM_API_KEY not set — skipping end-to-end generation strategy.")

    return results


def save_results_json(metrics: list[RetrievalMetrics], path: Path) -> None:
    """Save evaluation results to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data: list[dict[str, Any]] = [
        {
            "strategy": m.strategy,
            "hit_rate": round(m.hit_rate, 4),
            "mrr": round(m.mrr, 4),
            "k": m.k,
            "num_queries": m.num_queries,
            "latency_p50_ms": round(m.latency_p50_ms, 1),
            "latency_p95_ms": round(m.latency_p95_ms, 1),
            "generation_latency_p50_ms": round(m.generation_latency_p50_ms, 1),
            "generation_latency_p95_ms": round(m.generation_latency_p95_ms, 1),
        }
        for m in metrics
    ]
    with path.open("w") as fh:
        json.dump(data, fh, indent=2)
    logger.info("Results saved to {}.", path)


def print_results_table(metrics: list[RetrievalMetrics], k: int = 10) -> None:
    """Render a rich-formatted table summarising evaluation results."""
    table = Table(
        title=f"Retrieval Evaluation  (n={metrics[0].num_queries if metrics else 0} queries, k={k})",
        show_lines=True,
        highlight=True,
    )
    has_gen = any(m.generation_latency_p50_ms > 0 for m in metrics)
    table.add_column("Strategy", style="bold cyan", no_wrap=True, min_width=24)
    table.add_column(f"Hit Rate @{k}", justify="right", style="green")
    table.add_column(f"MRR @{k}", justify="right", style="green")
    table.add_column("Retrieval p50", justify="right")
    table.add_column("Retrieval p95", justify="right")
    if has_gen:
        table.add_column("Gen p50", justify="right", style="yellow")
        table.add_column("Gen p95", justify="right", style="yellow")

    best_hr = max(m.hit_rate for m in metrics)
    best_mrr = max(m.mrr for m in metrics)

    for m in metrics:
        hr_str = f"[bold]{m.hit_rate:.4f}[/bold]" if m.hit_rate == best_hr else f"{m.hit_rate:.4f}"
        mrr_str = f"[bold]{m.mrr:.4f}[/bold]" if m.mrr == best_mrr else f"{m.mrr:.4f}"
        row = [
            m.strategy,
            hr_str,
            mrr_str,
            f"{m.latency_p50_ms:.1f} ms",
            f"{m.latency_p95_ms:.1f} ms",
        ]
        if has_gen:
            row.append(f"{m.generation_latency_p50_ms:.0f} ms" if m.generation_latency_p50_ms else "-")
            row.append(f"{m.generation_latency_p95_ms:.0f} ms" if m.generation_latency_p95_ms else "-")
        table.add_row(*row)

    console.print(table)
