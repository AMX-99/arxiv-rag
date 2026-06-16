"""BM25 sparse keyword retrieval backed by an in-memory BM25Okapi index.

The index is loaded once at construction time from the pickle file produced
by ``DualIndexer``.  Top-k selection uses ``numpy.argpartition`` (O(n log k)
rather than a full sort) so it stays fast even for large corpora.
"""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from src.config import Settings, get_settings
from src.exceptions import IndexNotFoundError, RetrievalError
from src.retrieval.base import BaseRetriever, RetrievedChunk

_RESERVED_PAYLOAD_KEYS = {"text", "doc_id", "chunk_index"}


class BM25Retriever(BaseRetriever):
    """
    Keyword retrieval using BM25Okapi over a pre-built inverted index.

    All state lives in memory after a single pickle load, so retrieval is
    effectively a matrix–vector multiply — extremely fast for corpora up to
    ~1 M chunks on commodity hardware.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._cfg = settings or get_settings()
        self._bm25: BM25Okapi
        self._chunk_uids: list[str]
        self._chunk_payloads: list[dict[str, Any]]
        self._load_index()

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """
        Return the top-k chunks ranked by BM25 relevance.

        Args:
            query: Search string (whitespace-tokenised internally to match
                the tokenisation applied during indexing).
            top_k: Result count.  Defaults to ``Settings.sparse_top_k``.

        Returns:
            List of RetrievedChunk sorted by descending BM25 score.
            Documents with a score of zero are excluded.

        Raises:
            RetrievalError: If BM25 scoring raises an unexpected error.
        """
        k = top_k if top_k is not None else self._cfg.sparse_top_k
        tokenised_query = query.lower().split()

        try:
            scores: np.ndarray = self._bm25.get_scores(tokenised_query)
        except Exception as exc:
            raise RetrievalError(f"BM25 scoring failed: {exc}") from exc

        # Partial sort — only moves top-k elements to the end of the array
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            payload = self._chunk_payloads[idx]
            results.append(
                RetrievedChunk(
                    uid=self._chunk_uids[idx],
                    text=payload.get("text", ""),
                    score=score,
                    doc_id=payload.get("doc_id", ""),
                    metadata={k: v for k, v in payload.items() if k not in _RESERVED_PAYLOAD_KEYS},
                )
            )
        return results

    def _load_index(self) -> None:
        path = self._cfg.bm25_index_path
        if not path.exists():
            raise IndexNotFoundError(
                f"BM25 index not found at '{path}'. "
                "Run `python scripts/ingest.py` first."
            )
        with path.open("rb") as fh:
            payload = pickle.load(fh)

        self._bm25 = payload["bm25"]
        self._chunk_uids = payload["chunk_uids"]
        self._chunk_payloads = payload["chunk_payloads"]
        logger.info("Loaded BM25 index ({:,} documents).", len(self._chunk_uids))
