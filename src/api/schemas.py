"""Pydantic schemas for the API layer.

Keeping schemas in a dedicated module (rather than inline in route handlers)
makes them importable by tests, client generators, and the OpenAPI spec.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RetrievalStrategy(StrEnum):
    """Available retrieval strategies exposed by the /search endpoint."""

    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description="Natural-language search query.",
        examples=["attention mechanism long-range dependencies"],
    )
    strategy: RetrievalStrategy = Field(
        default=RetrievalStrategy.HYBRID_RERANK,
        description="Retrieval strategy to use.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of results to return.",
    )
    generate: bool = Field(
        default=True,
        description="Whether to generate an LLM answer from the top chunks.",
    )


class ChunkResult(BaseModel):
    uid: str = Field(description="Stable chunk identifier ({doc_id}__{chunk_index}).")
    text: str = Field(description="Chunk text as stored in the index.")
    score: float = Field(description="Relevance score (higher is better; scale varies by strategy).")
    doc_id: str = Field(description="Parent ArXiv paper ID.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Paper metadata: title, authors, categories, published date.",
    )


class SearchResponse(BaseModel):
    query: str
    strategy: RetrievalStrategy
    results: list[ChunkResult]
    answer: str | None = Field(default=None, description="LLM-generated answer grounded in the retrieved chunks.")
    latency_ms: float = Field(description="End-to-end server-side latency in milliseconds.")


class HealthResponse(BaseModel):
    status: str
    version: str = "0.1.0"
