"""Evaluation harness CLI.

Runs all retrieval strategies (+ full pipeline with generation if LLM_API_KEY
is set) and saves results to results/retrieval_eval.json.

Usage
-----
    python scripts/evaluate.py
    python scripts/evaluate.py --eval-path data/eval_queries.jsonl --k 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from src.config import get_settings
from src.evaluation.harness import print_results_table, run_evaluation, save_results_json

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate all retrieval strategies.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--eval-path", type=Path, default=Path("data/eval_queries.jsonl"),
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, default=Path("results/retrieval_eval.json"),
        help="Where to save JSON results.",
    )
    args = parser.parse_args()

    cfg = get_settings()
    metrics = run_evaluation(eval_path=args.eval_path, k=args.k, settings=cfg)
    print_results_table(metrics, k=args.k)

    save_results_json(metrics, args.output)
    console.print(f"[green]Results saved to {args.output}[/green]")


if __name__ == "__main__":
    main()
