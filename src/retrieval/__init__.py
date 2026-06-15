"""Retrieval backends: dense · sparse · fusion · reranker."""
from src.retrieval.base import BaseRetriever, RetrievedChunk
from src.retrieval.dense import DenseRetriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import BM25Retriever

__all__ = [
    "BaseRetriever",
    "RetrievedChunk",
    "DenseRetriever",
    "BM25Retriever",
    "reciprocal_rank_fusion",
    "CrossEncoderReranker",
]
