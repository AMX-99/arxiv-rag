"""Shared pytest fixtures.

Fixtures that require heavy dependencies (Qdrant, GPU models) are excluded
from this file — the unit tests in this suite are intentionally dependency-free
so they run in CI without any Docker services.
"""
from __future__ import annotations

import pytest

from src.ingestion.chunker import SentenceAwareChunker
from src.retrieval.base import RetrievedChunk


@pytest.fixture(scope="session")
def chunker() -> SentenceAwareChunker:
    """A chunker configured with a small token budget for easy testing."""
    return SentenceAwareChunker(
        tokenizer_name="sentence-transformers/all-MiniLM-L6-v2",
        max_tokens=64,
        overlap_sentences=1,
    )


@pytest.fixture
def sample_chunks() -> list[RetrievedChunk]:
    """Ten synthetic RetrievedChunk objects ranked by descending score."""
    return [
        RetrievedChunk(
            uid=f"doc_{i}__0",
            text=f"Sample text for document {i}.",
            score=float(10 - i),
            doc_id=f"doc_{i}",
            metadata={"title": f"Paper {i}"},
        )
        for i in range(10)
    ]
