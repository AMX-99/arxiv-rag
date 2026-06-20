"""Fine-tune a SentenceTransformer on MS MARCO using MultipleNegativesRankingLoss.

Strategy
--------
MultipleNegativesRankingLoss (Henderson et al., 2017) treats every other
example in the mini-batch as an in-batch hard negative.  This is both
memory-efficient and highly effective for retrieval tasks when combined with
a large batch size (≥ 64).  No explicit negative mining is required.

Dataset
-------
MS MARCO v1.1 (microsoft/ms_marco on HuggingFace).  We extract the first
selected passage per query to build (anchor, positive) pairs, then pass them
directly to the MNR loss.

Usage
-----
    python scripts/finetune.py            # uses settings from .env
    python scripts/finetune.py --help
"""
from __future__ import annotations

import math
from pathlib import Path

from datasets import load_dataset
from loguru import logger
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

from src.config import Settings, get_settings


def _load_msmarco_pairs(num_samples: int) -> tuple[list[str], list[str]]:
    """
    Extract (query, positive_passage) pairs from MS MARCO v1.1.

    MS MARCO passages have an ``is_selected`` flag that marks the ground-truth
    answer passage.  We take the first selected passage per query and discard
    queries with no selected passage.

    Args:
        num_samples: Upper bound on training examples to load.

    Returns:
        Parallel (queries, passages) lists of equal length.
    """
    logger.info("Loading MS MARCO v1.1 (first run may download ~1 GB)…")
    dataset = load_dataset("ms_marco", "v1.1", split=f"train[:{num_samples}]")

    queries: list[str] = []
    passages: list[str] = []

    for example in dataset:
        query = example["query"]
        selected = [
            p
            for p, flag in zip(
                example["passages"]["passage_text"],
                example["passages"]["is_selected"],
            )
            if flag == 1
        ]
        if not selected:
            continue

        queries.append(query)
        passages.append(selected[0])

    logger.info("Extracted {:,} (query, passage) training pairs.", len(queries))
    return queries, passages


def finetune(settings: Settings | None = None) -> Path:
    """
    Fine-tune the embedding model and save the checkpoint.

    Args:
        settings: Optional Settings override.  Reads from the environment
            (or .env file) when not supplied.

    Returns:
        Path to the saved fine-tuned model directory.
    """
    cfg = settings or get_settings()

    # ── Load base model ───────────────────────────────────────────────────────
    model = SentenceTransformer(cfg.embedder_name)

    # ── Build training data ───────────────────────────────────────────────────
    queries, passages = _load_msmarco_pairs(cfg.finetune_num_samples)
    train_examples = [InputExample(texts=[q, p]) for q, p in zip(queries, passages)]

    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=cfg.finetune_batch_size,
        drop_last=True,  # MNR loss requires uniform batch size
    )

    # ── Loss ──────────────────────────────────────────────────────────────────
    loss = losses.MultipleNegativesRankingLoss(model)

    # ── Training ──────────────────────────────────────────────────────────────
    total_steps = len(train_dataloader) * cfg.finetune_epochs
    warmup_steps = math.ceil(total_steps * 0.10)

    logger.info(
        "Fine-tuning for {} epoch(s) ({} steps, {} warmup).",
        cfg.finetune_epochs,
        total_steps,
        warmup_steps,
    )

    output_dir = cfg.finetune_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model.fit(
        train_objectives=[(train_dataloader, loss)],
        epochs=cfg.finetune_epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": cfg.finetune_lr},
        output_path=str(output_dir),
        show_progress_bar=True,
        save_best_model=True,
    )

    logger.info("Fine-tuned model saved to {}.", output_dir)
    return output_dir
