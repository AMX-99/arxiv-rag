"""Benchmark CLI: evaluate all strategies and optionally export results to CSV.

Extends ``evaluate.py`` with CSV export for including numbers in the README
results table or a Google Sheet.

Usage
-----
    python scripts/benchmark.py
    python scripts/benchmark.py --output results/benchmark.csv --k 10
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rich.console import Console

from src.config import get_settings
from src.evaluation.harness import print_results_table, run_evaluation
from src.evaluation.metrics import RetrievalMetrics

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark retrieval strategies and optionally export to CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--eval-path", type=Path, default=Path("data/eval_queries.jsonl"),
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Write CSV results to this path (optional).",
    )
    args = parser.parse_args()

    if not args.eval_path.exists():
        console.print(f"[red]Eval file not found: {args.eval_path}[/red]")
        raise SystemExit(1)

    console.print("[bold]Running benchmark…[/bold]")
    metrics = run_evaluation(eval_path=args.eval_path, k=args.k, settings=get_settings())
    print_results_table(metrics, k=args.k)

    if args.output:
        _write_csv(metrics, args.output)
        console.print(f"[green]Results written to {args.output}[/green]")


def _write_csv(metrics: list[RetrievalMetrics], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["strategy", "hit_rate", "mrr", "k", "num_queries",
                  "latency_p50_ms", "latency_p95_ms"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics:
            writer.writerow({
                "strategy": m.strategy,
                "hit_rate": round(m.hit_rate, 4),
                "mrr": round(m.mrr, 4),
                "k": m.k,
                "num_queries": m.num_queries,
                "latency_p50_ms": round(m.latency_p50_ms, 1),
                "latency_p95_ms": round(m.latency_p95_ms, 1),
            })


if __name__ == "__main__":
    main()
