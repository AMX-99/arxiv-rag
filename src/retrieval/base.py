"""Abstract base for all retrieval backends.

Defines the ``RetrievedChunk`` data class that every retriever returns and
the ``BaseRetriever`` ABC that enforces a uniform interface so retrieval
strategies are interchangeable at the call site.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievedChunk:
    """Uniform representation of a single retrieved document chunk.

    ``score`` semantics vary by backend (cosine similarity for dense,
    BM25 score for sparse, cross-encoder logit for reranker) but are always
    higher-is-better so callers can sort without knowing the backend.
    """

    uid: str                       # stable chunk identifier: ``{doc_id}__{chunk_index}``
    text: str
    score: float
    doc_id: str                    # parent document identifier (ArXiv ID)
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)


class BaseRetriever(ABC):
    """Interface that every retrieval backend must satisfy."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """
        Return the top-k most relevant chunks for *query*.

        Args:
            query: Natural-language search string.
            top_k: Maximum number of results to return.

        Returns:
            List of RetrievedChunk sorted by descending relevance.
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
