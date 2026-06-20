"""Embedder: a thin stateful wrapper around SentenceTransformer.

Handles device placement, batched inference, and L2 normalisation.
Import this class wherever embeddings need to be produced so that the
model is loaded exactly once and shared across components.
"""
from __future__ import annotations

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.exceptions import EmbedderError


class Embedder:
    """
    Wraps a SentenceTransformer model with a simplified encoding interface.

    Responsibilities
    ----------------
    * Load the model on the configured device (cpu / cuda / mps).
    * Expose a single ``encode`` method that accepts a list of strings and
      returns an L2-normalised float32 numpy array.
    * Report the embedding dimension so downstream code (Qdrant collection
      creation, shape assertions) can access it without a dummy forward pass.
    """

    def __init__(
        self,
        model_name: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._cfg = settings or get_settings()
        name = model_name or self._cfg.embedder_name
        device = self._cfg.embedder_device

        logger.info("Loading embedder '{}' on '{}'.", name, device)
        try:
            self._model = SentenceTransformer(name, device=device)
        except Exception as exc:
            raise EmbedderError(f"Failed to load embedder '{name}': {exc}") from exc

        self.embedding_dim: int = self._model.get_sentence_embedding_dimension()
        logger.info("Embedder ready (dim={}).", self.embedding_dim)

    def encode(
        self,
        texts: list[str],
        batch_size: int | None = None,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Encode a list of strings into L2-normalised embeddings.

        Args:
            texts: Non-empty list of input strings.
            batch_size: Override ``Settings.embedder_batch_size``.
            normalize_embeddings: Apply L2 normalisation (required for
                cosine similarity with Qdrant; default ``True``).
            show_progress_bar: Show tqdm bar for large batches.

        Returns:
            ``float32`` array of shape ``(len(texts), embedding_dim)``.

        Raises:
            EmbedderError: If *texts* is empty or inference fails.
        """
        if not texts:
            raise EmbedderError("Cannot encode an empty text list.")

        bs = batch_size if batch_size is not None else self._cfg.embedder_batch_size

        try:
            vectors: np.ndarray = self._model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise EmbedderError(f"Embedding inference failed: {exc}") from exc

        return vectors

    def __repr__(self) -> str:
        return (
            f"Embedder(model='{self._cfg.embedder_name}', "
            f"dim={self.embedding_dim}, device='{self._cfg.embedder_device}')"
        )
