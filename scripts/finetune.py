"""Embedder fine-tuning CLI.

Fine-tunes ``sentence-transformers/all-MiniLM-L6-v2`` on 50 k MS MARCO
(query, passage) pairs using MultipleNegativesRankingLoss and saves the
checkpoint to ``models/finetuned-embedder/``.

Approximate wall-clock time
----------------------------
* CPU (8-core): ~2.5 hours
* GPU (RTX 3080): ~20 minutes

Usage
-----
    python scripts/finetune.py
    FINETUNE_NUM_SAMPLES=10000 python scripts/finetune.py   # quick smoke test
"""
from __future__ import annotations

from rich.console import Console

from src.config import get_settings
from src.embedder.finetune import finetune

console = Console()


def main() -> None:
    cfg = get_settings()
    console.print(
        f"[cyan]Fine-tuning '{cfg.embedder_name}' on "
        f"{cfg.finetune_num_samples:,} MS MARCO pairs…[/cyan]"
    )
    output = finetune(cfg)
    console.print(f"[bold green]✓ Model saved to {output}[/bold green]")


if __name__ == "__main__":
    main()
