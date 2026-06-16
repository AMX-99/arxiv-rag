"""Dense retrieval via cosine-similarity ANN search in Qdrant."""
from __future__ import annotations

from loguru import logger
from qdrant_client import QdrantClient

from src.config import Settings, get_settings
from src.embedder.model import Embedder
from src.exceptions import IndexNotFoundError, RetrievalError
from src.retrieval.base import BaseRetriever, RetrievedChunk

# Keys that live in the Qdrant payload but are not part of ``metadata``
_RESERVED_PAYLOAD_KEYS = {"uid", "text", "doc_id", "chunk_index", "token_count"}


class DenseRetriever(BaseRetriever):
    """
    Retrieves chunks by cosine similarity between the query embedding and
    pre-indexed document embeddings stored in Qdrant.

    The query is encoded with the same model used during ingestion.
    Qdrant returns approximate nearest neighbours using HNSW.
    """

    def __init__(
        self,
        embedder: Embedder,
        settings: Settings | None = None,
    ) -> None:
        self._embedder = embedder
        self._cfg = settings or get_settings()
        self._client = QdrantClient(url=self._cfg.qdrant_url)
        self._collection = self._cfg.qdrant_collection
        self._verify_collection()

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """
        Embed *query* and return the nearest neighbours from Qdrant.

        Args:
            query: Search string.
            top_k: Result count.  Defaults to ``Settings.dense_top_k``.

        Returns:
            List of RetrievedChunk sorted by descending cosine similarity.

        Raises:
            RetrievalError: If the Qdrant search call fails.
        """
        k = top_k if top_k is not None else self._cfg.dense_top_k
        query_vector = self._embedder.encode([query])[0].tolist()

        try:
            hits = self._client.search(
                collection_name=self._collection,
                query_vector=query_vector,
                limit=k,
                with_payload=True,
            )
        except Exception as exc:
            raise RetrievalError(f"Qdrant search failed: {exc}") from exc

        return [
            RetrievedChunk(
                uid=hit.payload.get("uid", str(hit.id)),
                text=hit.payload.get("text", ""),
                score=float(hit.score),
                doc_id=hit.payload.get("doc_id", ""),
                metadata={k: v for k, v in hit.payload.items() if k not in _RESERVED_PAYLOAD_KEYS},
            )
            for hit in hits
        ]

    def _verify_collection(self) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection not in existing:
            raise IndexNotFoundError(
                f"Qdrant collection '{self._collection}' not found. "
                "Run `python scripts/ingest.py` first."
            )
