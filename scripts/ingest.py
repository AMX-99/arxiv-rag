"""Ingestion pipeline CLI.

Fetches ArXiv papers, chunks them, and indexes into Qdrant + BM25.
After the first run, papers are cached as JSONL so re-indexing is fast.

Usage
-----
    python scripts/ingest.py
    python scripts/ingest.py --max-papers 100 --recreate
    python scripts/ingest.py --cache data/papers.jsonl   # skip download
"""
from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger
from rich.console import Console

from src.config import get_settings
from src.embedder.model import Embedder
from src.ingestion.chunker import SentenceAwareChunker
from src.ingestion.indexer import DualIndexer
from src.ingestion.loader import ArxivLoader

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest ArXiv CS/ML papers into the RAG index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--max-papers", type=int, default=None,
        help="Override arxiv_max_papers from config.",
    )
    parser.add_argument(
        "--cache", type=Path, default=None,
        help="Path to JSONL cache file.  Skips download when it exists.",
    )
    parser.add_argument(
        "--recreate", action="store_true",
        help="Drop and recreate the Qdrant collection before indexing.",
    )
    args = parser.parse_args()

    cfg = get_settings()

    # ── Initialise components ─────────────────────────────────────────────────
    loader = ArxivLoader(settings=cfg)
    chunker = SentenceAwareChunker(
        tokenizer_name=cfg.embedder_name,
        max_tokens=cfg.chunk_max_tokens,
        overlap_sentences=cfg.chunk_overlap_sentences,
    )
    embedder = Embedder(settings=cfg)
    indexer = DualIndexer(embedder=embedder, settings=cfg)

    # ── Load papers ───────────────────────────────────────────────────────────
    cache_path = args.cache or (cfg.data_dir / "papers.jsonl")

    if cache_path.exists():
        console.print(f"[cyan]Loading papers from cache:[/cyan] {cache_path}")
        papers = loader.load_from_jsonl(cache_path)
    else:
        console.print("[cyan]Fetching papers from the ArXiv API…[/cyan]")
        paper_iter = loader.fetch(max_results=args.max_papers)
        loader.save_to_jsonl(paper_iter, cache_path)
        papers = loader.load_from_jsonl(cache_path)

    # ── Chunk ─────────────────────────────────────────────────────────────────
    documents = [
        {
            "text": p.full_text,
            "doc_id": p.arxiv_id,
            "metadata": {
                "title": p.title,
                "authors": p.authors[:5],  # cap list length for Qdrant payload
                "categories": p.categories,
                "published": p.published,
            },
        }
        for p in papers
        if p.full_text.strip()
    ]

    console.print(f"[cyan]Chunking {len(documents):,} documents…[/cyan]")
    chunks = chunker.chunk_batch(documents)
    console.print(f"[cyan]Produced {len(chunks):,} chunks.[/cyan]")

    # ── Index ─────────────────────────────────────────────────────────────────
    indexer.index(chunks, recreate_collection=args.recreate)
    console.print("[bold green]✓ Ingestion complete.[/bold green]")


if __name__ == "__main__":
    main()
