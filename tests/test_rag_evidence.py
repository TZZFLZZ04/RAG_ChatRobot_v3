from __future__ import annotations

import pytest

from app.rag.evidence import (
    EvidenceMatch,
    compute_document_key_from_bytes,
    evidence_page_indices,
    match_evidence_against_chunks,
    normalize_evidence_text,
    text_sha256,
)
from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvidenceLabel


DOCUMENT_KEY = "sha256:" + "a" * 64

EVIDENCE_TEXT = (
    "摘要应简洁地总结研究目标、方法、主要发现和意义，"
    "确保摘要清晰、连贯，同时遵循学术领域的具体指南和惯例。"
)


def make_label(**overrides) -> RagEvidenceLabel:
    payload = {
        "evidence_id": "abstract-components",
        "document_key": DOCUMENT_KEY,
        "source_name": "handbook.pdf",
        "page_start": 5,
        "page_end": 5,
        "section": "写摘要",
        "text": EVIDENCE_TEXT,
        "relevance_grade": 2,
    }
    payload.update(overrides)
    return RagEvidenceLabel.model_validate(payload)


def make_chunk(
    chunk_id: str,
    content: str,
    *,
    page: int | None = 4,
    document_key: str | None = DOCUMENT_KEY,
    source_name: str = "handbook.pdf",
) -> RetrievedChunk:
    metadata: dict = {}
    if page is not None:
        metadata["page"] = page
    if document_key is not None:
        metadata["document_key"] = document_key
    return RetrievedChunk(
        document_id="document-1",
        chunk_id=chunk_id,
        source_name=source_name,
        source_path=f"data/raw/{source_name}",
        chunk_index=0,
        score=0.9,
        content=content,
        metadata=metadata,
    )


def test_normalize_evidence_text_collapses_pdf_line_breaks() -> None:
    raw = "摘要应简洁地总结研究目\n标、方法、主要发现和意义，\r\n确保摘要清晰、连贯。"
    normalized = normalize_evidence_text(raw)

    assert "\n" not in normalized
    assert "摘要应简洁地总结研究目标、方法、主要发现和意义，确保摘要清晰、连贯。" == normalized


def test_text_sha256_is_computed_on_normalized_text() -> None:
    a = text_sha256("摘要应简洁地总结研究目\n标、方法")
    b = text_sha256("摘要应简洁地总结研究目标、方法")

    assert a == b
    assert a.startswith("sha256:")


def test_document_key_is_sha256_of_raw_bytes() -> None:
    key = compute_document_key_from_bytes(b"hello")

    assert key == "sha256:2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_evidence_pages_convert_one_based_labels_to_zero_based_indices() -> None:
    label = make_label(page_start=5, page_end=6)

    assert evidence_page_indices(label) == (4, 5)


def test_evidence_page_start_must_be_one_based_and_positive() -> None:
    with pytest.raises(ValueError):
        make_label(page_start=0)


def test_same_evidence_is_matched_across_two_different_chunk_boundaries() -> None:
    label = make_label()

    coarse = [make_chunk("coarse-0", EVIDENCE_TEXT + "此外还有无关的补充说明。")]
    fine = [
        make_chunk("fine-0", "摘要应简洁地总结研究目标、方法、"),
        make_chunk("fine-1", "主要发现和意义，确保摘要清晰、连贯，同时遵循学术领域的具体指南和惯例。"),
    ]

    coarse_matches = match_evidence_against_chunks(labels=[label], chunks=coarse)
    fine_matches = match_evidence_against_chunks(labels=[label], chunks=fine)

    assert coarse_matches[0].matched is True
    assert fine_matches[0].matched is True
    assert coarse_matches[0].effective_grade == fine_matches[0].effective_grade == 2


def test_partial_coverage_downgrades_grade_instead_of_matching_fully() -> None:
    label = make_label()
    partial = [make_chunk("partial-0", "摘要应简洁地总结研究目标、方法、")]

    matches = match_evidence_against_chunks(labels=[label], chunks=partial)

    assert matches[0].matched is True
    assert matches[0].effective_grade == 1
    assert matches[0].coverage_ratio < 1.0


def test_unrelated_chunk_does_not_match_evidence() -> None:
    label = make_label()
    unrelated = [make_chunk("other-0", "本节介绍如何撰写投稿信以及审稿人反馈的处理流程。")]

    matches = match_evidence_against_chunks(labels=[label], chunks=unrelated)

    assert matches[0].matched is False
    assert matches[0].effective_grade == 0
    assert matches[0].matched_chunk_ids == []


def test_page_mismatch_prevents_match_even_when_text_is_identical() -> None:
    label = make_label(page_start=5, page_end=5)
    wrong_page = [make_chunk("wrong-page", EVIDENCE_TEXT, page=20)]

    matches = match_evidence_against_chunks(labels=[label], chunks=wrong_page)

    assert matches[0].matched is False
    assert "page" in (matches[0].rejection_reason or "")


def test_chunk_without_page_metadata_still_matches_on_text_and_records_note() -> None:
    label = make_label()
    no_page = [make_chunk("no-page", EVIDENCE_TEXT, page=None)]

    matches = match_evidence_against_chunks(labels=[label], chunks=no_page)

    assert matches[0].matched is True
    assert matches[0].page_verified is False


def test_document_key_match_is_reported_as_strong_key() -> None:
    label = make_label()
    chunks = [make_chunk("c0", EVIDENCE_TEXT)]

    matches = match_evidence_against_chunks(labels=[label], chunks=chunks)

    assert matches[0].document_match_basis == "document_key"


def test_missing_document_key_falls_back_to_source_name_and_is_reported() -> None:
    label = make_label()
    chunks = [make_chunk("c0", EVIDENCE_TEXT, document_key=None)]

    matches = match_evidence_against_chunks(labels=[label], chunks=chunks)

    assert matches[0].matched is True
    assert matches[0].document_match_basis == "source_name"


def test_wrong_document_key_is_rejected_even_with_matching_source_name() -> None:
    label = make_label()
    chunks = [make_chunk("c0", EVIDENCE_TEXT, document_key="sha256:" + "b" * 64)]

    matches = match_evidence_against_chunks(labels=[label], chunks=chunks)

    assert matches[0].matched is False
    assert matches[0].document_match_basis == "rejected"


def test_matches_record_every_contributing_chunk_in_rank_order() -> None:
    label = make_label()
    chunks = [
        make_chunk("rank-1", "完全无关的内容。"),
        make_chunk("rank-2", "摘要应简洁地总结研究目标、方法、"),
        make_chunk("rank-3", "主要发现和意义，确保摘要清晰、连贯，同时遵循学术领域的具体指南和惯例。"),
    ]

    matches = match_evidence_against_chunks(labels=[label], chunks=chunks)

    assert matches[0].matched_chunk_ids == ["rank-2", "rank-3"]
    assert matches[0].first_matched_rank == 2


def test_evidence_match_is_independent_of_keyword_score() -> None:
    """§5.4: evidence matching must not reuse the retrieval keyword scorer."""
    import inspect

    import app.rag.evidence as evidence_module

    source = inspect.getsource(evidence_module)
    assert "compute_keyword_score" not in source
    assert "rerank_chunk_score" not in source


def test_evidence_match_dataclass_is_serializable_for_reports() -> None:
    label = make_label()
    matches = match_evidence_against_chunks(labels=[label], chunks=[make_chunk("c0", EVIDENCE_TEXT)])

    assert isinstance(matches[0], EvidenceMatch)
    payload = matches[0].to_dict()
    assert payload["evidence_id"] == "abstract-components"
    assert payload["effective_grade"] == 2
