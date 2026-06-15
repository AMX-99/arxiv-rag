"""Sentence-aware chunker with sliding window overlap.

Splits text into overlapping chunks that don't cut sentences in half.
Token counting uses the same tokenizer as the embedding model so chunks
actually fit in the model's context window.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import nltk
from transformers import AutoTokenizer

from src.config import Settings, get_settings


@dataclass
class Chunk:
    """One text chunk with metadata about where it came from."""

    text: str
    chunk_index: int      # position within the parent doc
    token_count: int
    doc_id: str
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        """Unique id used as the qdrant point key."""
        return f"{self.doc_id}__{self.chunk_index}"

    @property
    def content_hash(self) -> str:
        """MD5 of the chunk text — used to deduplicate identical passages."""
        return hashlib.md5(self.text.encode()).hexdigest()


class SentenceAwareChunker:
    """
    Chunks text by accumulating sentences until we hit max_tokens,
    then starts a new window with the last N sentences as overlap.

    Falls back to word-level splitting for sentences that are too long
    on their own (rare but happens with things like long equations).
    """

    def __init__(
        self,
        tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_tokens: int = 256,
        overlap_sentences: int = 2,
    ) -> None:
        self._ensure_nltk_resources()
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences

    # ── Public API ────────────────────────────────────────────────────────────

    def chunk(
        self,
        text: str,
        doc_id: str,
        extra_metadata: dict[str, object] | None = None,
    ) -> list[Chunk]:
        """
        Chunk a single document.

        Args:
            text: Raw document text.
            doc_id: Stable identifier for the source document.
            extra_metadata: Arbitrary key-value pairs attached to every chunk
                (e.g. title, authors, published date).

        Returns:
            Ordered list of Chunk objects; empty list if *text* is blank.
        """
        if not text.strip():
            return []

        sentences = nltk.sent_tokenize(text)
        metadata = extra_metadata or {}
        chunks: list[Chunk] = []
        window: list[str] = []
        window_tokens: int = 0
        chunk_index: int = 0

        i = 0
        while i < len(sentences):
            sentence = sentences[i]
            sent_tokens = self._count_tokens(sentence)

            # ── Oversized single sentence: flush + hard-split ──────────────
            if sent_tokens > self.max_tokens:
                if window:
                    chunks.append(self._make_chunk(window, window_tokens, chunk_index, doc_id, metadata))
                    chunk_index += 1
                    window, window_tokens = [], 0

                for fragment in self._hard_split(sentence):
                    frag_tokens = self._count_tokens(fragment)
                    chunks.append(self._make_chunk([fragment], frag_tokens, chunk_index, doc_id, metadata))
                    chunk_index += 1
                i += 1
                continue

            # ── Window full: flush, then start next window with overlap ────
            if window_tokens + sent_tokens > self.max_tokens and window:
                chunks.append(self._make_chunk(window, window_tokens, chunk_index, doc_id, metadata))
                chunk_index += 1

                overlap = window[-self.overlap_sentences :]
                window = list(overlap)
                window_tokens = sum(self._count_tokens(s) for s in window)

            window.append(sentence)
            window_tokens += sent_tokens
            i += 1

        # ── Flush remaining sentences ──────────────────────────────────────
        if window:
            chunks.append(self._make_chunk(window, window_tokens, chunk_index, doc_id, metadata))

        return chunks

    def chunk_batch(self, documents: Sequence[dict[str, object]]) -> list[Chunk]:
        """
        Chunk a batch of documents.

        Args:
            documents: Each dict must contain ``"text"`` (str) and ``"doc_id"``
                (str).  An optional ``"metadata"`` key may carry a dict of
                arbitrary payload forwarded to every chunk.

        Returns:
            Flat list of all chunks across all documents, in input order.
        """
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(
                self.chunk(
                    text=str(doc["text"]),
                    doc_id=str(doc["doc_id"]),
                    extra_metadata=doc.get("metadata"),  # type: ignore[arg-type]
                )
            )
        return all_chunks

    # ── Private helpers ───────────────────────────────────────────────────────

    def _count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def _hard_split(self, text: str) -> Iterator[str]:
        """Yield word-level fragments that each fit within max_tokens."""
        words = text.split()
        current: list[str] = []
        current_tokens = 0

        for word in words:
            word_tokens = self._count_tokens(word)
            if current_tokens + word_tokens > self.max_tokens and current:
                yield " ".join(current)
                current, current_tokens = [], 0
            current.append(word)
            current_tokens += word_tokens

        if current:
            yield " ".join(current)

    @staticmethod
    def _make_chunk(
        sentences: list[str],
        token_count: int,
        index: int,
        doc_id: str,
        metadata: dict[str, object],
    ) -> Chunk:
        return Chunk(
            text=" ".join(sentences),
            chunk_index=index,
            token_count=token_count,
            doc_id=doc_id,
            metadata=metadata,
        )

    @staticmethod
    def _ensure_nltk_resources() -> None:
        for resource in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{resource}")
            except LookupError:
                nltk.download(resource, quiet=True)
