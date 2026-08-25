"""Fact-level completeness, scored independently of retrieval.

§5.4 forbids reusing compute_keyword_score here. That function decides what gets recalled, so
reusing it would make a chunk recalled for sharing query terms automatically "support" any
answer sharing those terms — the metric would confirm itself.

The judge is also unavailable: it failed calibration and must not gate anything (§7.3.2).

So facts are judged against human-annotated anchors: short phrases that survive paraphrase,
chosen when the fact is written, with synonyms declared explicitly. That keeps the decision
independent of retrieval scoring and traceable to a specific fact_id.
"""

from __future__ import annotations

import pytest

from app.rag.facts import score_fact_completeness
from app.schemas.rag_eval import RagRequiredFact


def fact(fact_id: str, anchors: list[str], *, weight: float = 1.0, alternatives=None) -> RagRequiredFact:
    return RagRequiredFact(
        fact_id=fact_id,
        description=f"fact {fact_id}",
        anchors=anchors,
        alternatives=alternatives or {},
        weight=weight,
        evidence_ids=["ev-1"],
    )


def test_answer_covering_every_anchor_is_complete() -> None:
    facts = [fact("objective", ["研究目标"]), fact("method", ["研究方法"])]
    answer = "摘要应概括研究目标与研究方法。"

    result = score_fact_completeness(required_facts=facts, answer=answer)

    assert result.completeness == 1.0
    assert result.missing_fact_ids == []


def test_missing_fact_is_reported_by_id() -> None:
    facts = [fact("objective", ["研究目标"]), fact("impact", ["意义"])]
    answer = "摘要应概括研究目标与研究方法。"

    result = score_fact_completeness(required_facts=facts, answer=answer)

    assert result.completeness == 0.5
    assert result.missing_fact_ids == ["impact"]


def test_weights_shift_completeness() -> None:
    facts = [fact("major", ["研究目标"], weight=3.0), fact("minor", ["意义"], weight=1.0)]
    answer = "摘要应概括研究目标。"

    result = score_fact_completeness(required_facts=facts, answer=answer)

    assert result.completeness == 0.75


def test_declared_synonym_counts_as_the_anchor() -> None:
    """Paraphrase must not be punished when the paraphrase was declared."""
    facts = [fact("objective", ["研究目标"], alternatives={"研究目标": ["研究目的"]})]
    answer = "摘要应说明研究目的。"

    result = score_fact_completeness(required_facts=facts, answer=answer)

    assert result.completeness == 1.0


def test_a_fact_needs_all_of_its_anchors() -> None:
    """Anchors within one fact are conjunctive: they are the parts that fact asserts."""
    facts = [fact("pair", ["两列", "中文表头"])]

    partial = score_fact_completeness(required_facts=facts, answer="用两列表格输出。")
    full = score_fact_completeness(required_facts=facts, answer="用带中文表头的两列表格输出。")

    assert partial.completeness == 0.0
    assert full.completeness == 1.0


def test_restating_the_question_wording_does_not_earn_credit() -> None:
    """§5.4 counter-example: high term overlap, factually wrong."""
    facts = [fact("same_language", ["相同语言"]), fact("avoid_vague", ["避免"])]
    wrong = "生成论文标题时，标题应满足哪些要求呢？这需要根据摘要和关键词来判断。"

    result = score_fact_completeness(required_facts=facts, answer=wrong)

    assert result.completeness == 0.0
    assert set(result.missing_fact_ids) == {"same_language", "avoid_vague"}


def test_no_required_facts_makes_completeness_unmeasurable() -> None:
    """None, not 0.0 — an unlabelled case has not failed, it simply cannot be scored."""
    result = score_fact_completeness(required_facts=[], answer="任何答案。")

    assert result.completeness is None
    assert result.missing_fact_ids == []


def test_empty_answer_scores_zero_when_facts_are_required() -> None:
    result = score_fact_completeness(required_facts=[fact("a", ["研究目标"])], answer="")

    assert result.completeness == 0.0


def test_whitespace_between_anchor_characters_is_tolerated() -> None:
    """PDF-derived and model-generated text both insert stray spaces in CJK."""
    facts = [fact("objective", ["研究目标"])]

    result = score_fact_completeness(required_facts=facts, answer="摘要应概括 研究 目标。")

    assert result.completeness == 1.0


def test_per_fact_detail_is_returned_for_diagnosis() -> None:
    facts = [fact("objective", ["研究目标"]), fact("impact", ["意义", "影响"])]

    result = score_fact_completeness(required_facts=facts, answer="摘要应概括研究目标与意义。")

    detail = {item.fact_id: item for item in result.facts}
    assert detail["objective"].covered is True
    assert detail["impact"].covered is False
    assert detail["impact"].missing_anchors == ["影响"]


def test_scoring_does_not_use_the_retrieval_keyword_scorer() -> None:
    """§5.4, checked on executable code so prose about the rule cannot fail it."""
    import ast
    import inspect

    import app.rag.facts as module

    tree = ast.parse(inspect.getsource(module))
    forbidden = {"compute_keyword_score", "rerank_chunk_score", "extract_search_terms"}

    referenced: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            referenced.add(node.id)
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                referenced.add(alias.name)

    assert not (referenced & forbidden), referenced & forbidden


def test_anchors_are_required_when_a_fact_is_declared() -> None:
    """A fact with no anchor could never be detected, so it must not be constructible."""
    with pytest.raises(ValueError):
        RagRequiredFact(fact_id="empty", description="d", anchors=[], evidence_ids=["ev-1"])
