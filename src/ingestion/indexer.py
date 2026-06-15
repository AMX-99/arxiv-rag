"""Dual indexer: writes chunks into both Qdrant and a BM25 pickle file.

Both indexes are built in one pass so they're always in sync.
BM25 is just pickled to disk — no extra database needed for the sparse side.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from uuid import uuid4

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.config import Settings, get_settings
from src.embedder.model import Embedder
from src.exceptions import IngestionError
from src.ingestion.chunker import Chunk


class DualIndexer:
    """
    Indexes a chunk corpus into both Qdrant (dense) and BM25 (sparse).

    Qdrant stores embeddings and full payload for dense ANN retrieval.
    BM25Okapi is pickled alongside chunk UIDs and payloads for keyword
    retrieval without a separate database dependency.
    """

    def __init__(
        self,
        embedder: Embedder,
        settings: Settings | None = None,
    ) -> None:
        self._embedder = embedder
        self._cfg = settings or get_settings()
        self._qdrant = QdrantClient(url=self._cfg.qdrant_url)

    # ── Public API ────────────────────────────────────────────────────────────

    def index(self, chunks: list[Chunk], recreate_collection: bool = False) -> None:
        """
        Embed and index all chunks.

        Args:
            chunks: Pre-processed Chunk objects from ``SentenceAwareChunker``.
            recreate_collection: Drop and recreate the Qdrant collection before
                upserting.  Set to ``True`` when re-indexing a new corpus.

        Raises:
            IngestionError: If *chunks* is empty.
        """
        if not chunks:
            raise IngestionError("Cannot index an empty chunk list.")

        # Deduplicate by content hash — identical passages from different docs
        # (e.g. boilerplate, repeated abstracts) only get indexed once
        seen: set[str] = set()
        unique: list[Chunk] = []
        for chunk in chunks:
            h = chunk.content_hash
            if h not in seen:
                seen.add(h)
                unique.append(chunk)

        duplicates = len(chunks) - len(unique)
        if duplicates:
            logger.info("Deduplication removed {:,} duplicate chunks.", duplicates)
        chunks = unique

        logger.info("Indexing {:,} chunks into Qdrant + BM25…", len(chunks))
        self._setup_qdrant_collection(recreate=recreate_collection)
        self._upsert_qdrant(chunks)
        self._build_bm25(chunks)
        logger.info("Indexing complete.")

    # ── Qdrant ────────────────────────────────────────────────────────────────

    def _setup_qdrant_collection(self, recreate: bool) -> None:
        name = self._cfg.qdrant_collection
        existing = {c.name for c in self._qdrant.get_collections().collections}

        if name in existing and recreate:
            self._qdrant.delete_collection(name)
            existing.discard(name)
            logger.info("Dropped existing Qdrant collection '{}'.", name)

        if name not in existing:
            self._qdrant.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=self._cfg.qdrant_vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '{}' (dim={}).", name, self._cfg.qdrant_vector_size)

    def _upsert_qdrant(self, chunks: list[Chunk]) -> None:
        batch_size = self._cfg.embedder_batch_size
        collection = self._cfg.qdrant_collection

        for start in tqdm(range(0, len(chunks), batch_size), desc="Qdrant upsert", unit="batch"):
            batch = chunks[start : start + batch_size]
            vectors = self._embedder.encode([c.text for c in batch])

            points = [
                PointStruct(
                    id=str(uuid4()),
                    vector=vec.tolist(),
                    payload={
                        "uid": chunk.uid,
                        "doc_id": chunk.doc_id,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "token_count": chunk.token_count,
                        "content_hash": chunk.content_hash,
                        **chunk.metadata,
                    },
                )
                for chunk, vec in zip(batch, vectors)
            ]
            self._qdrant.upsert(collection_name=collection, points=points)

    # ── BM25 ──────────────────────────────────────────────────────────────────

    def _build_bm25(self, chunks: list[Chunk]) -> None:
        """Build BM25Okapi index and serialise it alongside lookup tables."""
        tokenised_corpus = [chunk.text.lower().split() for chunk in chunks]
        bm25 = BM25Okapi(tokenised_corpus)

        payload = {
            "bm25": bm25,
            "corpus": tokenised_corpus,
            "chunk_uids": [c.uid for c in chunks],
            "chunk_payloads": [
                {
                    "text": c.text,
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    **c.metadata,
                }
                for c in chunks
            ],
        }

        index_path = self._cfg.bm25_index_path
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info("BM25 index ({:,} docs) saved to {}.", len(chunks), index_path)
