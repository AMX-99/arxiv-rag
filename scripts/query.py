"""Quick query tool — runs the full RAG pipeline from the command line.

Usage
-----
    python scripts/query.py "what is the attention mechanism?"
    python scripts/query.py "explain BERT" --strategy hybrid --no-generate
    python scripts/query.py "what is LoRA?" --top-k 3
"""
from __future__ import annotations

import argparse
import time

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from src.config import get_settings
from src.embedder.model import Embedder
from src.generation.generator import Generator
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import BM25Retriever

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the ArXiv RAG system.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("query", help="Your question.")
    parser.add_argument(
        "--strategy",
        default="hybrid_rerank",
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-generate", action="store_true", help="Skip LLM generation.")
    args = parser.parse_args()

    cfg = get_settings()

    # ── Load components ───────────────────────────────────────────────────────
    console.print("[dim]Loading models…[/dim]")
    embedder = Embedder(settings=cfg)
    dense = DenseRetriever(embedder=embedder, settings=cfg)
    bm25 = BM25Retriever(settings=cfg)
    reranker = CrossEncoderReranker(settings=cfg)

    # ── Retrieve ──────────────────────────────────────────────────────────────
    t0 = time.perf_counter()

    match args.strategy:
        case "dense":
            chunks = dense.retrieve(args.query, top_k=args.top_k)
        case "bm25":
            chunks = bm25.retrieve(args.query, top_k=args.top_k)
        case "hybrid":
            d = dense.retrieve(args.query, top_k=cfg.dense_top_k)
            s = bm25.retrieve(args.query, top_k=cfg.sparse_top_k)
            chunks = reciprocal_rank_fusion(d, s, k=cfg.rrf_k)[: args.top_k]
        case "hybrid_rerank":
            d = dense.retrieve(args.query, top_k=cfg.dense_top_k)
            s = bm25.retrieve(args.query, top_k=cfg.sparse_top_k)
            fused = reciprocal_rank_fusion(d, s, k=cfg.rrf_k)
            chunks = reranker.rerank(args.query, fused, top_k=args.top_k)

    retrieval_ms = (time.perf_counter() - t0) * 1_000

    # ── Generate ──────────────────────────────────────────────────────────────
    answer: str | None = None
    generation_ms: float = 0.0

    if not args.no_generate and cfg.llm_api_key:
        t1 = time.perf_counter()
        generator = Generator(settings=cfg)
        answer = generator.generate(args.query, chunks[:3])
        generation_ms = (time.perf_counter() - t1) * 1_000
    elif not args.no_generate and not cfg.llm_api_key:
        console.print("[yellow]LLM_API_KEY not set — skipping generation.[/yellow]")

    # ── Print results ─────────────────────────────────────────────────────────
    console.print()
    console.print(Rule(f"[bold]Query:[/bold] {args.query}", style="indigo"))
    console.print()

    if answer:
        console.print(Panel(
            answer,
            title="[bold]Answer[/bold]",
            border_style="indigo",
            padding=(1, 2),
        ))
        console.print()

    console.print("[bold]Source chunks:[/bold]")
    for i, chunk in enumerate(chunks, 1):
        title = chunk.metadata.get("title", chunk.doc_id)
        console.print(f"\n  [cyan][{i}][/cyan] [bold]{title}[/bold]  "
                      f"[dim](score: {chunk.score:.4f})[/dim]")
        console.print(f"      {chunk.text[:250].strip()}…")

    console.print()
    console.print(
        f"[dim]retrieval: {retrieval_ms:.0f}ms"
        + (f"  generation: {generation_ms:.0f}ms" if generation_ms else "")
        + f"  strategy: {args.strategy}[/dim]"
    )


if __name__ == "__main__":
    main()
