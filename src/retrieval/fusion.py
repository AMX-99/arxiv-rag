"""Reciprocal Rank Fusion — merges dense + sparse ranked lists.

Based on Cormack et al. SIGIR 2009. The idea is simple: for each document,
sum up 1/(k + rank) across all lists it appears in. No score normalization
needed, which is great because cosine sim and BM25 scores are on totally
different scales anyway.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.retrieval.base import RetrievedChunk


def reciprocal_rank_fusion(
    *ranked_lists: list[RetrievedChunk],
    k: int = 60,  # k=60 is the default from the paper, works well in practice
) -> list[RetrievedChunk]:
    """
    Merge ranked lists using RRF scores: sum of 1/(k + rank) across lists.

    Args:
        *ranked_lists: Ranked result lists, best first.
        k: Smoothing constant (default 60 from Cormack 2009).

    Returns:
        Merged list sorted by descending RRF score.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    text_store: dict[str, str] = {}
    doc_id_store: dict[str, str] = {}
    metadata_store: dict[str, dict[str, Any]] = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            rrf_scores[chunk.uid] += 1.0 / (k + rank)
            # First-seen wins for provenance fields
            if chunk.uid not in text_store:
                text_store[chunk.uid] = chunk.text
                doc_id_store[chunk.uid] = chunk.doc_id
                metadata_store[chunk.uid] = chunk.metadata

    return [
        RetrievedChunk(
            uid=uid,
            text=text_store[uid],
            score=score,
            doc_id=doc_id_store[uid],
            metadata=metadata_store[uid],
        )
        for uid, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    ]
