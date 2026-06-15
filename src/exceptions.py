"""Domain-specific exception hierarchy for the RAG pipeline.

All public exceptions inherit from RAGError so callers can catch the entire
family with a single ``except RAGError`` clause when needed.
"""
from __future__ import annotations


class RAGError(Exception):
    """Base exception for all RAG pipeline errors."""


class IngestionError(RAGError):
    """Raised when document loading, chunking, or indexing fails."""


class RetrievalError(RAGError):
    """Raised when a retrieval backend encounters an unrecoverable error."""


class EmbedderError(RAGError):
    """Raised for embedder initialisation or inference failures."""


class IndexNotFoundError(RAGError):
    """Raised when a required index (BM25 pickle or Qdrant collection) is absent."""


class ConfigurationError(RAGError):
    """Raised for invalid or mutually-inconsistent configuration values."""
