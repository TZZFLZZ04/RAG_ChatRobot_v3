"""Separate a denominator change from a retrieval change when labels are added.

Adding grade-1 spans lowers evidence recall without retrieval getting any worse: the new
spans are sibling passages elsewhere in the corpus and are not always in Top-K. Reporting
that drop without saying which cause it had would read as a quality regression.

The two label sets are scored against the *same* fixed chunk set, so any difference here can
only come from the labels. Synthetic chunks keep this free to run and independent of a live
index or a saved report.
"""

from __future__ import annotations

from app.rag.evidence import match_evidence_against_chunks
from app.rag.evidence_groups import evaluate_group_sufficiency
from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvidenceLabel

DOCUMENT_KEY = "sha256:" + "b" * 64
SUFFICIENT = "摘要应简洁地总结研究目标、方法、主要发现和意义，确保摘要清晰、连贯。"
SIBLING = "学术润色涉及对论文草稿的语言、语法、逻辑和结构进行改进，以提高其清晰度。"


def chunk(chunk_id: str, content: str, *, page: int) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="doc-1",
        chunk_id=chunk_id,
        source_name="p.pdf",
        source_path="raw/p.pdf",
        chunk_index=0,
        score=0.9,
        content=content,
        metadata={"page": page, "document_key": DOCUMENT_KEY},
    )


def label(evidence_id: str, text: str, *, page: int, grade: int, group: str | None = None):
    return RagEvidenceLabel(
        evidence_id=evidence_id,
        document_key=DOCUMENT_KEY,
        source_name="p.pdf",
        page_start=page,
        page_end=page,
        text=text,
        relevance_grade=grade,
        alternative_group=group,
    )


def score(labels, chunks) -> tuple[float, float | None]:
    matches = match_evidence_against_chunks(labels=labels, chunks=chunks)
    recall = sum(1 for m in matches if m.matched) / len(matches) if matches else 0.0
    sufficiency = evaluate_group_sufficiency(labels=labels, matches=matches).sufficiency
    return recall, sufficiency


def test_adding_a_grade_one_span_lowers_recall_without_touching_sufficiency() -> None:
    """The exact shape of the v1 -> v2 change."""
    chunks = [chunk("c0", SUFFICIENT, page=4)]
    v1 = [label("sufficient", SUFFICIENT, page=5, grade=2)]
    v2 = v1 + [label("sibling", SIBLING, page=9, grade=1)]

    v1_recall, v1_sufficiency = score(v1, chunks)
    v2_recall, v2_sufficiency = score(v2, chunks)

    assert v1_recall == 1.0
    assert v2_recall == 0.5
    # Grade 1 never enters the sufficiency requirement, so it cannot move.
    assert v1_sufficiency == v2_sufficiency == 1.0


def test_the_recall_drop_is_fully_explained_by_the_new_denominator() -> None:
    """No pre-existing span may lose its match when spans are only added."""
    chunks = [chunk("c0", SUFFICIENT, page=4)]
    v1 = [label("sufficient", SUFFICIENT, page=5, grade=2)]
    v2 = v1 + [label("sibling", SIBLING, page=9, grade=1)]

    v1_matched = {m.evidence_id for m in match_evidence_against_chunks(labels=v1, chunks=chunks) if m.matched}
    v2_matched = {m.evidence_id for m in match_evidence_against_chunks(labels=v2, chunks=chunks) if m.matched}

    assert v1_matched <= v2_matched


def test_a_retrieved_grade_one_span_raises_recall_back() -> None:
    chunks = [chunk("c0", SUFFICIENT, page=4), chunk("c1", SIBLING, page=8)]
    labels = [
        label("sufficient", SUFFICIENT, page=5, grade=2),
        label("sibling", SIBLING, page=9, grade=1),
    ]

    recall, sufficiency = score(labels, chunks)

    assert recall == 1.0
    assert sufficiency == 1.0


def test_grouping_an_alternative_does_not_raise_the_sufficiency_bar() -> None:
    """Labelling a second sufficient passage must not demand that both be retrieved."""
    chunks = [chunk("c0", SUFFICIENT, page=4)]
    ungrouped = [
        label("primary", SUFFICIENT, page=5, grade=2),
        label("alt", SIBLING, page=9, grade=2),
    ]
    grouped = [
        label("primary", SUFFICIENT, page=5, grade=2, group="pair"),
        label("alt", SIBLING, page=9, grade=2, group="pair"),
    ]

    _, ungrouped_sufficiency = score(ungrouped, chunks)
    _, grouped_sufficiency = score(grouped, chunks)

    # Two independent grade-2 spans require both; the same pair grouped requires either.
    assert ungrouped_sufficiency == 0.0
    assert grouped_sufficiency == 1.0


def test_recall_still_counts_every_group_member_individually() -> None:
    """Grouping changes sufficiency semantics only; recall keeps its per-span denominator."""
    chunks = [chunk("c0", SUFFICIENT, page=4)]
    grouped = [
        label("primary", SUFFICIENT, page=5, grade=2, group="pair"),
        label("alt", SIBLING, page=9, grade=2, group="pair"),
    ]

    recall, _ = score(grouped, chunks)

    assert recall == 0.5
