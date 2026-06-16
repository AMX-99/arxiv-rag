"""Cross-encoder reranker for final result re-scoring.

Cross-encoders run full attention over (query, passage) pairs and produce
a single relevance logit.  They are more accurate than bi-encoders but
O(n) in inference cost, so they should only be applied to a small candidate
set (20–40 documents) produced by a fast first-stage retriever.
"""
from __future__ import annotations

from loguru import logger
from sentence_transformers import CrossEncoder

from src.config import Settings, get_settings
from src.exceptions import RetrievalError
from src.retrieval.base import RetrievedChunk


class CrossEncoderReranker:
    """
    Re-scores a candidate list using a cross-encoder model and returns
    the top-k results in the new ranking.

    The model is loaded once at construction and kept in memory.
    Inference is batched (the full candidate list is scored in one call).
    """

    def __init__(
        self,
        model_name: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._cfg = settings or get_settings()
        name = model_name or self._cfg.reranker_name
        logger.info("Loading cross-encoder '{}'.", name)
        self._model = CrossEncoder(name, max_length=512)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Re-score *candidates* for *query* and return top-k.

        Args:
            query: The user's search string.
            candidates: First-stage retrieval results (order does not matter).
            top_k: Number of results to return.  Defaults to
                ``Settings.rerank_top_k``.

        Returns:
            Reranked list truncated to *top_k*, best first.

        Raises:
            RetrievalError: If cross-encoder inference raises an exception.
        """
        k = top_k if top_k is not None else self._cfg.rerank_top_k

        if not candidates:
            return []

        pairs = [(query, chunk.text) for chunk in candidates]

        try:
            raw_scores: list[float] = self._model.predict(pairs).tolist()
        except Exception as exc:
            raise RetrievalError(f"Cross-encoder inference failed: {exc}") from exc

        ranked = sorted(zip(raw_scores, candidates), key=lambda x: x[0], reverse=True)

        return [
            RetrievedChunk(
                uid=chunk.uid,
                text=chunk.text,
                score=float(score),
                doc_id=chunk.doc_id,
                metadata=chunk.metadata,
            )
            for score, chunk in ranked[:k]
        ]
