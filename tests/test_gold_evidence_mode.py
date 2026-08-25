"""Gold Evidence mode: answer from the labelled evidence instead of from retrieval.

This is the only way to tell two very different failures apart (§5.3):

  gold complete, actual incomplete   -> retrieval is losing the evidence
  both incomplete                    -> the generator cannot use evidence it was handed

Without it, a low fact_completeness is unattributable.

Strictly a diagnostic. Enabling it on a serving path would hand the model the answer, so the
production chat path must never reach this code.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.rag.gold_context import build_gold_evidence_context
from app.schemas.rag_eval import RagEvidenceLabel


def label(evidence_id: str, text: str, *, grade: int = 2, group: str | None = None):
    return RagEvidenceLabel(
        evidence_id=evidence_id,
        document_key="sha256:" + "c" * 64,
        source_name="p.pdf",
        page_start=1,
        page_end=1,
        text=text,
        relevance_grade=grade,
        alternative_group=group,
    )


def test_context_contains_the_necessary_evidence_text() -> None:
    labels = [label("a", "摘要应概括研究目标。"), label("b", "并说明研究方法。")]

    result = build_gold_evidence_context(labels)

    assert "摘要应概括研究目标。" in result.context
    assert "并说明研究方法。" in result.context
    assert result.included_evidence_ids == ["a", "b"]


def test_grade_one_evidence_is_excluded() -> None:
    """Gold context means *sufficient* evidence; grade 1 is supporting material.

    Including it would test a context the sufficiency definition never claimed was enough.
    """
    labels = [label("needed", "必需证据。"), label("extra", "补充材料。", grade=1)]

    result = build_gold_evidence_context(labels)

    assert result.included_evidence_ids == ["needed"]
    assert "补充材料。" not in result.context


def test_only_one_member_of_an_alternative_group_is_included() -> None:
    """Either alternative is sufficient, so including both would inflate the context."""
    labels = [
        label("first", "第一种表述。", group="pair"),
        label("second", "第二种表述。", group="pair"),
    ]

    result = build_gold_evidence_context(labels)

    assert result.included_evidence_ids == ["first"]
    assert result.skipped_alternative_ids == ["second"]


def test_groups_are_still_all_represented() -> None:
    labels = [
        label("g1a", "组一。", group="g1"),
        label("g1b", "组一备选。", group="g1"),
        label("g2a", "组二。", group="g2"),
    ]

    result = build_gold_evidence_context(labels)

    assert result.included_evidence_ids == ["g1a", "g2a"]


def test_ungrouped_evidence_is_all_included() -> None:
    labels = [label("a", "甲。"), label("b", "乙。"), label("c", "丙。")]

    assert len(build_gold_evidence_context(labels).included_evidence_ids) == 3


def test_no_grade_two_evidence_yields_an_empty_context() -> None:
    """Signals "cannot run gold mode here" rather than silently producing a partial one."""
    result = build_gold_evidence_context([label("only", "补充。", grade=1)])

    assert result.context == ""
    assert result.included_evidence_ids == []


def test_empty_labels_yield_an_empty_context() -> None:
    result = build_gold_evidence_context([])

    assert result.context == ""


def test_order_is_stable_across_calls() -> None:
    labels = [label("b", "乙。"), label("a", "甲。")]

    first = build_gold_evidence_context(labels)
    second = build_gold_evidence_context(labels)

    assert first.included_evidence_ids == second.included_evidence_ids == ["b", "a"]


def test_each_block_is_attributed_to_its_source() -> None:
    result = build_gold_evidence_context([label("a", "内容。")])

    assert "p.pdf" in result.context


def test_gold_context_is_not_reachable_from_the_chat_service() -> None:
    """A serving path using gold evidence would be handing the model the answer."""
    import inspect

    import app.services.chat_service as chat_service

    source = inspect.getsource(chat_service)
    assert "gold_context" not in source
    assert "build_gold_evidence_context" not in source


def test_settings_are_not_required() -> None:
    """Callable from a diagnostic script without wiring the whole app."""
    labels = [label("a", "内容。")]

    assert build_gold_evidence_context(labels).context
    assert isinstance(SimpleNamespace(), SimpleNamespace)
