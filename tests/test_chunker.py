"""Unit tests for SentenceAwareChunker.

These tests exercise the chunking logic without touching Qdrant or
any embedding model (the tokenizer is loaded from HuggingFace cache).
"""
from __future__ import annotations

import pytest

from src.ingestion.chunker import Chunk, SentenceAwareChunker

# ── Fixtures ──────────────────────────────────────────────────────────────────

SHORT_TEXT = "Hello world. This is a test sentence."

MULTI_SENTENCE_TEXT = (
    "Attention mechanisms have revolutionised natural language processing. "
    "The transformer architecture relies on self-attention to model long-range dependencies. "
    "Unlike recurrent networks, transformers process all tokens in parallel. "
    "This enables much faster training on modern hardware accelerators. "
    "BERT and GPT are prominent examples of transformer-based language models. "
    "Recent work has extended transformers to vision, audio, and multimodal tasks."
)

# ── Tests ─────────────────────────────────────────────────────────────────────

def test_chunk_returns_list_of_chunk_objects(chunker: SentenceAwareChunker) -> None:
    result = chunker.chunk(SHORT_TEXT, doc_id="test")
    assert isinstance(result, list)
    assert all(isinstance(c, Chunk) for c in result)


def test_chunk_empty_text_returns_empty_list(chunker: SentenceAwareChunker) -> None:
    assert chunker.chunk("", doc_id="empty") == []
    assert chunker.chunk("   \n  ", doc_id="blank") == []


def test_chunk_uids_are_unique(chunker: SentenceAwareChunker) -> None:
    chunks = chunker.chunk(MULTI_SENTENCE_TEXT, doc_id="paper1")
    uids = [c.uid for c in chunks]
    assert len(uids) == len(set(uids)), "Chunk UIDs must be unique within a document."


def test_chunk_uid_format(chunker: SentenceAwareChunker) -> None:
    chunks = chunker.chunk(SHORT_TEXT, doc_id="2401.00001")
    for chunk in chunks:
        assert chunk.uid.startswith("2401.00001__")


def test_chunk_respects_token_budget(chunker: SentenceAwareChunker) -> None:
    chunks = chunker.chunk(MULTI_SENTENCE_TEXT, doc_id="paper2")
    # Allow a small buffer for tokenizer rounding at sentence boundaries
    for chunk in chunks:
        assert chunk.token_count <= chunker.max_tokens + 5, (
            f"Chunk {chunk.uid} has {chunk.token_count} tokens, "
            f"exceeding budget of {chunker.max_tokens}."
        )


def test_chunk_covers_full_text(chunker: SentenceAwareChunker) -> None:
    chunks = chunker.chunk(MULTI_SENTENCE_TEXT, doc_id="paper3")
    joined = " ".join(c.text for c in chunks)
    # Key phrases should appear in at least one chunk
    for phrase in ["Attention mechanisms", "BERT and GPT", "multimodal tasks"]:
        assert phrase in joined, f"Phrase '{phrase}' missing from chunked output."


def test_chunk_metadata_propagated_to_all_chunks(chunker: SentenceAwareChunker) -> None:
    meta = {"title": "Test Paper", "published": "2024-01-01"}
    chunks = chunker.chunk(SHORT_TEXT, doc_id="doc1", extra_metadata=meta)
    for chunk in chunks:
        assert chunk.metadata.get("title") == "Test Paper"
        assert chunk.metadata.get("published") == "2024-01-01"


def test_chunk_batch_produces_chunks_for_all_docs(chunker: SentenceAwareChunker) -> None:
    docs = [
        {"text": SHORT_TEXT, "doc_id": "a"},
        {"text": MULTI_SENTENCE_TEXT, "doc_id": "b"},
    ]
    all_chunks = chunker.chunk_batch(docs)
    doc_ids = {c.doc_id for c in all_chunks}
    assert doc_ids == {"a", "b"}


def test_chunk_batch_empty_doc_is_skipped(chunker: SentenceAwareChunker) -> None:
    docs = [
        {"text": "", "doc_id": "empty"},
        {"text": SHORT_TEXT, "doc_id": "valid"},
    ]
    all_chunks = chunker.chunk_batch(docs)
    assert all(c.doc_id == "valid" for c in all_chunks)


def test_chunk_index_is_zero_based_and_sequential(chunker: SentenceAwareChunker) -> None:
    chunks = chunker.chunk(MULTI_SENTENCE_TEXT, doc_id="paper4")
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))
