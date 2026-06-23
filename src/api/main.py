"""FastAPI app.

Models and index clients are loaded once in the lifespan startup
and stored on app.state so routes can access them via dependency injection.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.dependencies import AppState
from src.api.routes import health, search
from src.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise ML models and index clients once at startup."""
    cfg = get_settings()
    logger.info("Starting up — loading models and index clients…")
    app.state.rag = AppState.build(cfg)
    logger.info("Application ready.")
    yield
    logger.info("Shutting down.")
    # Models and clients are reference-counted; GC handles cleanup.


def create_app() -> FastAPI:
    """Application factory: construct and configure the FastAPI instance."""
    app = FastAPI(
        title="ArXiv RAG API",
        description=(
            "Hybrid retrieval-augmented search over ArXiv CS/ML papers. "
            "Combines dense embeddings (Qdrant ANN), BM25 keyword search, "
            "Reciprocal Rank Fusion, and cross-encoder reranking."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # restrict to your frontend origin in production
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(health.router, prefix="/api/v1", tags=["health"])
    app.include_router(search.router, prefix="/api/v1", tags=["search"])

    return app


# ASGI entrypoint — referenced by Uvicorn and docker-compose
app = create_app()
