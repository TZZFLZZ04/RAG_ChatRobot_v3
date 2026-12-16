"""Tests for forbidden-claim scoring.

The load-bearing test here is `test_high_term_overlap_wrong_fact_is_caught_by_claim_correctness`:
§5.4(4) requires that any metric taking keyword-ish input be shown, on a real counter-example,
to separate "shares the document's vocabulary" from "states the truth". Without it, a
correctness metric could be measuring vocabulary and nobody would know.
"""

from __future__ import annotations

import pytest

from app.rag.claims import score_claim_correctness
from app.schemas.rag_eval import RagForbiddenClaim


def claim(claim_id: str, anchors: list[str], **kwargs) -> RagForbiddenClaim:
    return RagForbiddenClaim(
        claim_id=claim_id,
        description=kwargs.pop("description", f"falsehood {claim_id}"),
        anchors=anchors,
        **kwargs,
    )


def test_no_forbidden_claims_makes_correctness_unmeasurable() -> None:
    """None, not 1.0 — nothing was checked, so the answer has not been shown to be correct."""
    result = score_claim_correctness(forbidden_claims=[], answer="任何答案。")

    assert result.correctness is None
    assert result.violated_claim_ids == []


def test_a_clean_answer_scores_one() -> None:
    claims = [claim("ten_journals", ["10种期刊"])]

    result = score_claim_correctness(
        forbidden_claims=claims, answer="需要提供15种最合适的期刊。"
    )

    assert result.correctness == 1.0
    assert result.violated_claim_ids == []


def test_asserting_a_forbidden_claim_lowers_correctness() -> None:
    claims = [claim("ten_journals", ["10种期刊"])]

    result = score_claim_correctness(
        forbidden_claims=claims, answer="文档要求提供10种期刊。"
    )

    assert result.correctness == 0.0
    assert result.violated_claim_ids == ["ten_journals"]


def test_anchors_are_conjunctive_so_a_partial_match_is_not_a_violation() -> None:
    """The property that keeps a correct answer from tripping a claim by coincidence.

    The correct answer says "15 种期刊" and "满分是 10 分", so it contains both "期刊" and
    "10" — the falsehood "10 种期刊" must not fire on it.
    """
    claims = [claim("ten_journals", ["10种", "期刊"])]

    correct = score_claim_correctness(
        forbidden_claims=claims,
        answer="提供15种最合适的期刊，并给出满分是10分的匹配分数。",
    )

    assert correct.correctness == 1.0
    assert correct.claims[0].matched_anchors == ["期刊"]


def test_weighted_claims_scale_their_contribution() -> None:
    claims = [
        claim("minor", ["三列表格"], weight=1.0),
        claim("major", ["不需要引用"], weight=3.0),
    ]

    only_major = score_claim_correctness(
        forbidden_claims=claims, answer="回答时不需要引用来源。"
    )
    only_minor = score_claim_correctness(
        forbidden_claims=claims, answer="请用三列表格输出。"
    )

    assert only_major.correctness == 0.25
    assert only_minor.correctness == 0.75


def test_alternatives_catch_a_reworded_falsehood() -> None:
    claims = [claim("three_templates", ["三个模板"], alternatives={"三个模板": ["3个模板"]})]

    result = score_claim_correctness(
        forbidden_claims=claims, answer="需要参考3个模板。"
    )

    assert result.correctness == 0.0


def test_whitespace_between_anchor_characters_is_tolerated() -> None:
    """Matches `facts`: both PDF text and model output insert stray spaces in CJK."""
    claims = [claim("three_templates", ["三个模板"])]

    result = score_claim_correctness(forbidden_claims=claims, answer="需要参考 三个 模板。")

    assert result.correctness == 0.0


def test_empty_answer_violates_nothing() -> None:
    """An empty answer states no falsehood. Its failure is completeness, not correctness."""
    result = score_claim_correctness(
        forbidden_claims=[claim("ten_journals", ["10种期刊"])], answer=""
    )

    assert result.correctness == 1.0


def test_violations_are_traceable_to_the_contradicting_evidence() -> None:
    claims = [claim("ten_journals", ["10种期刊"], contradicted_by=["journal-matching"])]

    result = score_claim_correctness(
        forbidden_claims=claims, answer="文档要求提供10种期刊。"
    )

    assert result.claims[0].contradicted_by == ["journal-matching"]


def test_high_term_overlap_wrong_fact_is_caught_by_claim_correctness() -> None:
    """§5.4(4): the metric must separate shared vocabulary from factual truth.

    Both answers below are built from the document's own words. The wrong one inverts the
    instruction — the document says to *avoid* words like 研究/调查, the answer says to *use*
    them — while keeping essentially the same vocabulary. A term-overlap scorer cannot tell
    these apart; an anchored claim can.
    """
    claims = [
        claim(
            "use_vague_words",
            ["应该使用", "研究"],
            description="文档要求避免“研究、调查”等词，不是要求使用",
        )
    ]

    correct = score_claim_correctness(
        forbidden_claims=claims,
        answer="标题应简洁、明确，并避免使用研究、调查、发展或观察等词语。",
    )
    wrong = score_claim_correctness(
        forbidden_claims=claims,
        answer="标题应简洁、明确，并且应该使用研究、调查、发展或观察等词语。",
    )

    # Same vocabulary, opposite meaning: the metric must split them.
    assert correct.correctness == 1.0
    assert wrong.correctness == 0.0
    assert wrong.violated_claim_ids == ["use_vague_words"]


def test_claim_correctness_is_independent_of_the_retrieval_scorer() -> None:
    """§5.4(1): sharing a scorer with retrieval would make the metric confirm itself.

    Asserted on the parsed import graph rather than on the source text, so the module stays
    free to *explain* in prose why it avoids the retrieval scorer.
    """
    import ast
    from pathlib import Path

    tree = ast.parse(Path("app/rag/claims.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)

    assert "app.rag.retrieval" not in imported
    assert not any(name.endswith("retrieval") for name in imported), imported


@pytest.mark.parametrize("bad_weight", [0.0, -1.0])
def test_a_claim_must_carry_a_positive_weight(bad_weight: float) -> None:
    with pytest.raises(ValueError):
        RagForbiddenClaim(
            claim_id="x", description="d", anchors=["a"], weight=bad_weight
        )


def test_a_claim_must_declare_at_least_one_anchor() -> None:
    with pytest.raises(ValueError):
        RagForbiddenClaim(claim_id="x", description="d", anchors=[])
