"""Contract tests for the annotated DeepSeek evidence dataset.

These guard the phase-3 promise that evidence labels are chunk-independent: the same
dataset must score different splitting strategies without manual relabeling.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.evidence import (
    compute_document_key_from_path,
    match_evidence_against_chunks,
    text_sha256,
)
from app.rag.loaders import load_documents_from_path
from app.rag.splitters import split_documents
from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset

DATASET_PATH = Path("data/evals/deepseek_academic_prompts_eval.json")
SOURCE_NAME = "50个顶级的DeepSeek学术论文指令，强烈建议收藏！.pdf"
PDF_PATH = Path(
    "data/raw/d737acb7-b510-4290-b6b3-94687841311b_"
    "50个顶级的DeepSeek学术论文指令，强烈建议收藏！.pdf"
)


@pytest.fixture(scope="module")
def dataset() -> RagEvaluationDataset:
    if not DATASET_PATH.exists():
        pytest.skip(f"{DATASET_PATH} is not available")
    return RagEvaluationDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))


def build_chunks(chunk_size: int, chunk_overlap: int, *, document_key: str | None) -> list[RetrievedChunk]:
    documents = load_documents_from_path(PDF_PATH)
    records = split_documents(
        documents,
        collection_id="collection-1",
        document_id="document-1",
        source_name=SOURCE_NAME,
        source_path=f"raw/{SOURCE_NAME}",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        document_key=document_key,
    )
    return [
        RetrievedChunk(
            document_id=record.document_id,
            chunk_id=record.chunk_id,
            source_name=record.source_name,
            source_path=record.source_path,
            chunk_index=record.chunk_index,
            score=1.0,
            content=record.chunk_text,
            metadata=record.metadata,
        )
        for record in records
    ]


def test_every_case_carries_evidence_labels(dataset: RagEvaluationDataset) -> None:
    missing = [case.case_id for case in dataset.cases if not case.relevant_evidence]

    assert len(dataset.cases) == 31
    assert missing == []


def test_evidence_ids_are_globally_unique(dataset: RagEvaluationDataset) -> None:
    ids = [label.evidence_id for case in dataset.cases for label in case.relevant_evidence]

    assert len(ids) == len(set(ids))


def test_every_label_stores_a_matching_quote_hash(dataset: RagEvaluationDataset) -> None:
    mismatched = [
        label.evidence_id
        for case in dataset.cases
        for label in case.relevant_evidence
        if label.text_sha256 and label.text_sha256 != text_sha256(label.text)
    ]

    assert mismatched == []


def test_grade_two_pages_stay_within_declared_evidence_pages(
    dataset: RagEvaluationDataset,
) -> None:
    """Applies to grade 2 only.

    metadata.evidence_pages records where the *sufficient* evidence lives. Grade-1 spans are
    sibling passages elsewhere in the corpus by definition, so requiring them onto the same
    pages would forbid grade 1 from existing at all.
    """
    violations: list[str] = []
    for case in dataset.cases:
        declared = set(case.metadata.get("evidence_pages", []))
        if not declared:
            continue
        for label in case.relevant_evidence:
            if label.relevance_grade < 2:
                continue
            labelled = set(range(label.page_start, label.page_end + 1))
            if not labelled <= declared:
                violations.append(f"{case.case_id}/{label.evidence_id}")

    assert violations == []


def test_grade_one_spans_exist_and_carry_a_page_of_their_own(
    dataset: RagEvaluationDataset,
) -> None:
    """Grade 1 must be present for graded nDCG to mean anything on real data (§5.6)."""
    grade_one = [
        label
        for case in dataset.cases
        for label in case.relevant_evidence
        if label.relevance_grade == 1
    ]

    assert grade_one, "dataset has no grade-1 spans"
    assert all(label.page_start >= 1 for label in grade_one)


def test_dataset_declares_the_document_key_of_the_annotated_pdf(dataset: RagEvaluationDataset) -> None:
    if not PDF_PATH.exists():
        pytest.skip("source PDF is not available")
    expected = compute_document_key_from_path(PDF_PATH)

    keys = {label.document_key for case in dataset.cases for label in case.relevant_evidence}

    assert keys == {expected}


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(500, 80), (300, 40), (900, 120)],
)
def test_all_evidence_remains_fully_covered_under_different_chunk_sizes(
    dataset: RagEvaluationDataset,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Re-chunking must not require relabeling: every span stays sufficiently covered."""
    if not PDF_PATH.exists():
        pytest.skip("source PDF is not available")
    chunks = build_chunks(chunk_size, chunk_overlap, document_key=compute_document_key_from_path(PDF_PATH))

    insufficient: list[str] = []
    for case in dataset.cases:
        matches = match_evidence_against_chunks(labels=case.relevant_evidence, chunks=chunks)
        for label, match in zip(case.relevant_evidence, matches):
            # Grade-1 labels are capped at effective grade 1 by construction, so only the
            # sufficient (grade-2) spans can be asserted to stay fully covered.
            if label.relevance_grade < 2:
                continue
            if match.effective_grade < 2:
                insufficient.append(f"{case.case_id}/{label.evidence_id}")

    assert insufficient == []


def test_evidence_still_matches_indexes_ingested_before_document_key_existed(
    dataset: RagEvaluationDataset,
) -> None:
    """Legacy chunks carry no document_key, so matching must fall back to source_name."""
    if not PDF_PATH.exists():
        pytest.skip("source PDF is not available")
    chunks = build_chunks(500, 80, document_key=None)

    bases: set[str] = set()
    insufficient: list[str] = []
    for case in dataset.cases:
        matches = match_evidence_against_chunks(labels=case.relevant_evidence, chunks=chunks)
        for label, match in zip(case.relevant_evidence, matches):
            bases.add(match.document_match_basis)
            # Grade-1 labels cap at effective grade 1, so only grade 2 can be asserted here.
            if label.relevance_grade < 2:
                continue
            if match.effective_grade < 2:
                insufficient.append(f"{case.case_id}/{label.evidence_id}")

    assert insufficient == []
    # The weaker basis must be reported rather than silently treated as a strong match.
    assert bases == {"source_name"}
