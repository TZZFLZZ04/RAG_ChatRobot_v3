"""Source metrics need a precision side, not only a "was it found at all" side.

`source_match` asks whether every expected source appeared somewhere in Top-K. On a
single-document collection that is 1.0 by construction. Adding topically adjacent distractors
did not change it either: with Top-K=20 the correct document is still present, so the metric
stays 1.0 while 17.3% of retrieved chunks came from distractors.

So the saturation is in the metric's definition, not in the corpus. Measuring wrong-source
retrieval needs the complementary question: what share of what came back actually belongs to
an expected source (proces.md §10 phase 6, 错误来源率).
"""

from __future__ import annotations

from types import SimpleNamespace

from app.schemas.chat import RetrievedChunk
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


def chunk(source_name: str, *, chunk_id: str = "c") -> RetrievedChunk:
    return RetrievedChunk(
        document_id="d",
        chunk_id=chunk_id,
        source_name=source_name,
        source_path=f"raw/{source_name}",
        chunk_index=0,
        score=0.9,
        content="内容",
        metadata={},
    )


def service() -> RagEvaluationService:
    settings = SimpleNamespace(
        rag_top_k=5,
        rag_score_threshold=0.0,
        rag_use_hybrid_search=False,
        rag_use_rerank=False,
        rag_hybrid_candidate_multiplier=1,
        rag_hybrid_rrf_k=60,
        rag_keyword_score_threshold=0.2,
    )
    return RagEvaluationService(
        retrieval_service=RetrievalService(vector_store_service=None, settings=settings),
        settings=settings,
    )


def build(chunks, expected):
    return service()._build_source_metrics(retrieved_chunks=chunks, expected_sources=expected)


def test_all_chunks_from_the_expected_source_is_full_precision() -> None:
    metrics = build([chunk("a.pdf", chunk_id="1"), chunk("a.pdf", chunk_id="2")], ["a.pdf"])

    assert metrics.source_match == 1.0
    assert metrics.source_precision == 1.0
    assert metrics.wrong_source_rate == 0.0
    assert metrics.wrong_source_count == 0


def test_distractor_chunks_lower_precision_while_match_stays_full() -> None:
    """The case the single-document collection could never produce."""
    chunks = [
        chunk("a.pdf", chunk_id="1"),
        chunk("distractor.pdf", chunk_id="2"),
        chunk("distractor.pdf", chunk_id="3"),
        chunk("a.pdf", chunk_id="4"),
    ]

    metrics = build(chunks, ["a.pdf"])

    # Expected source was found, so match saturates as before.
    assert metrics.source_match == 1.0
    # Precision is what actually sees the distractors.
    assert metrics.source_precision == 0.5
    assert metrics.wrong_source_rate == 0.5
    assert metrics.wrong_source_count == 2


def test_wrong_sources_are_listed_for_diagnosis() -> None:
    chunks = [chunk("a.pdf", chunk_id="1"), chunk("noise.pdf", chunk_id="2")]

    metrics = build(chunks, ["a.pdf"])

    assert metrics.wrong_sources == ["noise.pdf"]


def test_wrong_sources_are_deduplicated_and_ordered_by_first_appearance() -> None:
    chunks = [
        chunk("z.pdf", chunk_id="1"),
        chunk("a.pdf", chunk_id="2"),
        chunk("y.pdf", chunk_id="3"),
        chunk("z.pdf", chunk_id="4"),
    ]

    metrics = build(chunks, ["a.pdf"])

    assert metrics.wrong_sources == ["z.pdf", "y.pdf"]


def test_no_chunk_from_an_expected_source_is_zero_precision_and_zero_match() -> None:
    metrics = build([chunk("noise.pdf", chunk_id="1")], ["a.pdf"])

    assert metrics.source_match == 0.0
    assert metrics.source_precision == 0.0
    assert metrics.wrong_source_rate == 1.0


def test_empty_retrieval_reports_precision_as_unmeasurable() -> None:
    """Zero precision would claim every retrieved chunk was wrong; none were retrieved."""
    metrics = build([], ["a.pdf"])

    assert metrics.source_precision is None
    assert metrics.wrong_source_rate is None
    assert metrics.wrong_source_count == 0


def test_path_only_differences_do_not_count_as_a_wrong_source() -> None:
    """Matching already tolerates path prefixes; precision must use the same rule."""
    chunk_with_path = RetrievedChunk(
        document_id="d",
        chunk_id="1",
        source_name="raw/a.pdf",
        source_path="data/raw/a.pdf",
        chunk_index=0,
        score=0.9,
        content="内容",
        metadata={},
    )

    metrics = build([chunk_with_path], ["a.pdf"])

    assert metrics.source_precision == 1.0
    assert metrics.wrong_sources == []


def test_multiple_expected_sources_are_all_accepted() -> None:
    chunks = [chunk("a.pdf", chunk_id="1"), chunk("b.pdf", chunk_id="2"), chunk("x.pdf", chunk_id="3")]

    metrics = build(chunks, ["a.pdf", "b.pdf"])

    assert metrics.source_match == 1.0
    assert metrics.source_precision is not None
    assert round(metrics.source_precision, 4) == 0.6667
    assert metrics.wrong_sources == ["x.pdf"]
