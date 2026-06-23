"""Application-wide dependency injection via FastAPI's DI system.

``AppState`` is constructed once during the lifespan startup event and stored
on ``app.state.rag``.  Route handlers receive it through ``AppStateDep``.
This pattern avoids module-level globals and makes unit testing straightforward
— just swap ``app.state.rag`` for a mock in the test client setup.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from src.config import Settings
from src.embedder.model import Embedder
from src.generation.generator import Generator
from src.retrieval.dense import DenseRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import BM25Retriever


@dataclass
class AppState:
    """Container for all long-lived ML models and index clients."""

    embedder: Embedder
    dense_retriever: DenseRetriever
    bm25_retriever: BM25Retriever
    reranker: CrossEncoderReranker
    generator: Generator
    settings: Settings

    @classmethod
    def build(cls, cfg: Settings) -> "AppState":
        """Construct and warm up all pipeline components.

        Called once during the FastAPI lifespan startup.  Model loading is
        synchronous; for async startup, wrap in ``asyncio.to_thread``.
        """
        embedder = Embedder(settings=cfg)
        dense = DenseRetriever(embedder=embedder, settings=cfg)
        bm25 = BM25Retriever(settings=cfg)
        reranker = CrossEncoderReranker(settings=cfg)
        generator = Generator(settings=cfg)
        return cls(
            embedder=embedder,
            dense_retriever=dense,
            bm25_retriever=bm25,
            reranker=reranker,
            generator=generator,
            settings=cfg,
        )


def get_app_state(request: Request) -> AppState:
    """FastAPI dependency: extract AppState from app.state."""
    return request.app.state.rag  # type: ignore[no-any-return]


# Convenience annotated type for route handler signatures
AppStateDep = Annotated[AppState, Depends(get_app_state)]
