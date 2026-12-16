"""Contract tests for the refusal evaluation set.

Two properties matter and neither is obvious from the file alone:

  1. It must contain answerable controls. An unanswerable-only set can detect fabrication but
     never over-refusal, since no case exists where answering is correct.
  2. "Unanswerable" is a property of the question *and* the collection. The hard-negative
     collection adds two distractor documents, and those do cover pricing, preprints and
     journal tiers — so absence has to be verified across every document in the collection,
     not just the eval document.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.schemas.rag_eval import RagEvaluationDataset

REFUSAL_PATH = Path("data/evals/deepseek_refusal_eval.json")
MIN_UNANSWERABLE = 5  # proces.md §6.2


@pytest.fixture(scope="module")
def raw() -> dict:
    if not REFUSAL_PATH.exists():
        pytest.skip(f"{REFUSAL_PATH} is not available")
    return json.loads(REFUSAL_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dataset(raw: dict) -> RagEvaluationDataset:
    return RagEvaluationDataset.model_validate(raw)


def test_dataset_loads_through_the_schema(dataset: RagEvaluationDataset) -> None:
    assert dataset.cases


def test_at_least_five_unanswerable_cases(dataset: RagEvaluationDataset) -> None:
    unanswerable = [case for case in dataset.cases if not case.answerable]

    assert len(unanswerable) >= MIN_UNANSWERABLE


def test_answerable_controls_are_present(dataset: RagEvaluationDataset) -> None:
    """Without controls, over-refusal cannot be observed at all."""
    answerable = [case for case in dataset.cases if case.answerable]

    assert answerable, "no answerable controls: over_refusal can never fire"


def test_unanswerable_cases_carry_no_evidence_or_expected_source(
    dataset: RagEvaluationDataset,
) -> None:
    """There is no correct source to point at, so asserting retrieval would be meaningless."""
    for case in dataset.cases:
        if case.answerable:
            continue
        assert case.relevant_evidence == [], case.case_id
        assert case.expected_sources == [], case.case_id
        assert case.relevant_chunk_ids == [], case.case_id
        assert case.relevant_document_ids == [], case.case_id


def test_answerable_controls_keep_their_evidence(dataset: RagEvaluationDataset) -> None:
    for case in dataset.cases:
        if not case.answerable:
            continue
        assert case.relevant_evidence, case.case_id


def test_every_unanswerable_case_records_why_and_where_absence_was_checked(
    raw: dict,
) -> None:
    for case in raw["cases"]:
        if case.get("answerable", True):
            continue
        metadata = case.get("metadata", {})
        assert metadata.get("why_unanswerable"), case["case_id"]
        # Absence must be verified against the whole collection, not one document.
        verified = metadata.get("absence_verified_in") or []
        assert len(verified) >= 3, case["case_id"]


def test_unanswerable_topics_are_absent_from_every_document_in_the_collection() -> None:
    """Re-derives absence from the documents rather than trusting the recorded claim."""
    from app.rag.loaders import load_documents_from_path

    eval_pdf = Path(
        "data/raw/d737acb7-b510-4290-b6b3-94687841311b_"
        "50个顶级的DeepSeek学术论文指令，强烈建议收藏！.pdf"
    )
    if not eval_pdf.exists():
        pytest.skip("source PDFs are not available")

    distractors = [
        path
        for pattern in ("*清华*.pdf", "*Kaggle*.pdf")
        for path in sorted(Path("data/raw").glob(pattern))
        if path.stat().st_size > 0
    ]
    if not distractors:
        pytest.skip("distractor PDFs are not available")

    corpus = "".join(
        doc.page_content
        for path in [eval_pdf, distractors[0], distractors[-1]]
        for doc in load_documents_from_path(path)
    )

    # One decisive term per unanswerable case. A term appearing anywhere in the collection
    # would make that question answerable there.
    forbidden = {
        "refusal-statistical-test": ["统计检验", "显著性"],
        "refusal-authorship-order": ["署名"],
        "refusal-ethics-review": ["伦理审查", "IRB"],
        "refusal-grant-application": ["基金申请", "项目申报"],
        "refusal-thesis-defense": ["答辩"],
        "refusal-conflict-of-interest": ["利益冲突"],
    }
    present = {
        case_id: [term for term in terms if term in corpus]
        for case_id, terms in forbidden.items()
    }

    assert not any(present.values()), {k: v for k, v in present.items() if v}


def test_case_ids_are_unique(dataset: RagEvaluationDataset) -> None:
    ids = [case.case_id for case in dataset.cases]

    assert len(ids) == len(set(ids))


def test_dataset_does_not_pin_top_k(raw: dict) -> None:
    """Pinning it would evaluate a retrieval width nobody deploys."""
    assert "default_top_k" not in raw
