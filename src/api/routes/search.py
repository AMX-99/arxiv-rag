"""Search endpoint with per-strategy dispatch.

The endpoint accepts a ``RetrievalStrategy`` enum value and routes to the
appropriate retrieval pipeline.  All strategies share the same result schema
so the frontend only needs one integration point.
"""
from __future__ import annotations

import time

from fastapi import APIRouter
from loguru import logger

from src.api.dependencies import AppStateDep
from src.api.schemas import ChunkResult, RetrievalStrategy, SearchRequest, SearchResponse
from src.retrieval.fusion import reciprocal_rank_fusion

router = APIRouter()


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Hybrid semantic search over ArXiv CS/ML papers",
)
async def search(request: SearchRequest, state: AppStateDep) -> SearchResponse:
    """
    Search the indexed ArXiv corpus using the requested retrieval strategy.

    **Strategies**

    | Value | Description |
    |---|---|
    | `dense` | Bi-encoder ANN via Qdrant (fast, semantic) |
    | `bm25` | BM25 keyword search (fast, exact-match) |
    | `hybrid` | Dense + BM25 merged with Reciprocal Rank Fusion |
    | `hybrid_rerank` | Hybrid + cross-encoder reranking (highest quality) |
    """
    cfg = state.settings
    t0 = time.perf_counter()

    match request.strategy:
        case RetrievalStrategy.DENSE:
            chunks = state.dense_retriever.retrieve(request.query, top_k=request.top_k)

        case RetrievalStrategy.BM25:
            chunks = state.bm25_retriever.retrieve(request.query, top_k=request.top_k)

        case RetrievalStrategy.HYBRID:
            dense = state.dense_retriever.retrieve(request.query, top_k=cfg.dense_top_k)
            sparse = state.bm25_retriever.retrieve(request.query, top_k=cfg.sparse_top_k)
            chunks = reciprocal_rank_fusion(dense, sparse, k=cfg.rrf_k)[: request.top_k]

        case RetrievalStrategy.HYBRID_RERANK:
            dense = state.dense_retriever.retrieve(request.query, top_k=cfg.dense_top_k)
            sparse = state.bm25_retriever.retrieve(request.query, top_k=cfg.sparse_top_k)
            fused = reciprocal_rank_fusion(dense, sparse, k=cfg.rrf_k)
            chunks = state.reranker.rerank(request.query, fused, top_k=request.top_k)

    # Generate answer from top chunks if requested
    answer: str | None = None
    if request.generate and chunks:
        try:
            answer = state.generator.generate(request.query, chunks[:3])
        except Exception as exc:
            # generation failure shouldn't break retrieval results
            logger.warning("Generation failed: {}", exc)
            answer = None

    latency_ms = (time.perf_counter() - t0) * 1_000

    logger.info(
        "search query={!r} strategy={} k={} results={} latency={:.1f}ms",
        request.query[:60],
        request.strategy,
        request.top_k,
        len(chunks),
        latency_ms,
    )

    return SearchResponse(
        query=request.query,
        strategy=request.strategy,
        results=[
            ChunkResult(
                uid=c.uid,
                text=c.text,
                score=round(c.score, 6),
                doc_id=c.doc_id,
                metadata=c.metadata,
            )
            for c in chunks
        ],
        answer=answer,
        latency_ms=round(latency_ms, 2),
    )
