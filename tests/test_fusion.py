"""Unit tests for the Reciprocal Rank Fusion implementation."""
from __future__ import annotations

import pytest

from src.retrieval.base import RetrievedChunk
from src.retrieval.fusion import reciprocal_rank_fusion


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_chunk(uid: str, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(uid=uid, text=f"text_{uid}", score=score, doc_id=uid, metadata={})


def uids(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.uid for c in chunks]


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_single_list_preserves_rank_order() -> None:
    lst = [make_chunk("a"), make_chunk("b"), make_chunk("c")]
    result = reciprocal_rank_fusion(lst)
    assert uids(result) == ["a", "b", "c"]


def test_document_appearing_in_both_lists_is_boosted() -> None:
    # "c" appears at rank 3 in list1 and rank 1 in list2 → highest RRF score
    list1 = [make_chunk("a"), make_chunk("b"), make_chunk("c")]
    list2 = [make_chunk("c"), make_chunk("d"), make_chunk("e")]
    result = reciprocal_rank_fusion(list1, list2)
    assert result[0].uid == "c", "Document in both lists should rank first."


def test_output_is_union_of_all_input_docs() -> None:
    list1 = [make_chunk("a"), make_chunk("b")]
    list2 = [make_chunk("c"), make_chunk("d")]
    result = reciprocal_rank_fusion(list1, list2)
    assert {c.uid for c in result} == {"a", "b", "c", "d"}


def test_scores_are_strictly_positive() -> None:
    lst = [make_chunk("x"), make_chunk("y"), make_chunk("z")]
    result = reciprocal_rank_fusion(lst)
    assert all(c.score > 0.0 for c in result)


def test_scores_are_in_descending_order() -> None:
    lst = [make_chunk(str(i)) for i in range(5)]
    result = reciprocal_rank_fusion(lst)
    scores = [c.score for c in result]
    assert scores == sorted(scores, reverse=True)


def test_empty_input_returns_empty_list() -> None:
    assert reciprocal_rank_fusion([]) == []


def test_single_doc_single_list_returns_that_doc() -> None:
    result = reciprocal_rank_fusion([make_chunk("only")])
    assert len(result) == 1
    assert result[0].uid == "only"


def test_k_parameter_scales_scores() -> None:
    """Lower k → higher score for rank-1 document (1/(1+k) > 1/(60+k))."""
    lst = [make_chunk("a"), make_chunk("b")]
    r_k1 = reciprocal_rank_fusion(lst, k=1)
    r_k60 = reciprocal_rank_fusion(lst, k=60)
    assert r_k1[0].score > r_k60[0].score


def test_text_and_metadata_from_first_occurrence_are_kept() -> None:
    """When a UID appears in multiple lists, provenance from the first list wins."""
    list1 = [RetrievedChunk(uid="x", text="from list1", score=1.0, doc_id="x", metadata={"src": 1})]
    list2 = [RetrievedChunk(uid="x", text="from list2", score=2.0, doc_id="x", metadata={"src": 2})]
    result = reciprocal_rank_fusion(list1, list2)
    assert result[0].text == "from list1"
    assert result[0].metadata["src"] == 1


def test_three_lists_aggregates_correctly() -> None:
    a = [make_chunk("common"), make_chunk("a_only")]
    b = [make_chunk("common"), make_chunk("b_only")]
    c = [make_chunk("common"), make_chunk("c_only")]
    result = reciprocal_rank_fusion(a, b, c)
    # "common" appears rank-1 in all three lists — should be first
    assert result[0].uid == "common"
