"""App config using pydantic-settings.

Everything is read from environment variables / .env file.
Import get_settings() instead of instantiating Settings directly
so we only create one instance (lru_cache).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir: Path = Field(default=Path("data"))
    models_dir: Path = Field(default=Path("models"))
    bm25_index_path: Path = Field(default=Path("data/bm25_index.pkl"))

    # ── Embedding model ───────────────────────────────────────────────────────
    embedder_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace model name used for dense embeddings.",
    )
    embedder_batch_size: int = Field(default=64)
    embedder_device: str = Field(default="cpu")

    # ── Reranker ──────────────────────────────────────────────────────────────
    reranker_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="HuggingFace cross-encoder model name.",
    )

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection: str = Field(default="arxiv_chunks")
    qdrant_vector_size: int = Field(default=384)  # all-MiniLM-L6-v2 output dim

    # ── Retrieval ─────────────────────────────────────────────────────────────
    dense_top_k: int = Field(default=20, description="Dense retrieval candidate count.")
    sparse_top_k: int = Field(default=20, description="BM25 candidate count.")
    rerank_top_k: int = Field(default=5, description="Final results after reranking.")
    rrf_k: int = Field(default=60, description="RRF smoothing constant (Cormack 2009).")

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_max_tokens: int = Field(default=256)
    chunk_overlap_sentences: int = Field(default=2)

    # ── ArXiv ingestion ───────────────────────────────────────────────────────
    arxiv_max_papers: int = Field(default=500)
    arxiv_query: str = Field(default="cat:cs.CL OR cat:cs.LG OR cat:cs.AI")

    # ── Fine-tuning ───────────────────────────────────────────────────────────
    finetune_num_samples: int = Field(default=50_000)
    finetune_epochs: int = Field(default=1)
    finetune_batch_size: int = Field(default=64)
    finetune_lr: float = Field(default=2e-5)
    finetune_output_dir: Path = Field(default=Path("models/finetuned-embedder"))

    # ── LLM / generation ─────────────────────────────────────────────────────
    llm_api_key: str = Field(default="", description="OpenAI API key.")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_base_url: str = Field(default="")

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    @field_validator("embedder_device")
    @classmethod
    def _validate_device(cls, v: str) -> str:
        allowed = {"cpu", "cuda", "mps"}
        if v not in allowed:
            raise ValueError(f"embedder_device must be one of {allowed}, got '{v}'")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the application-wide Settings singleton."""
    return Settings()
