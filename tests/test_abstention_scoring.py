"""Abstention accuracy: did the system decline exactly when it should have?

`answerable` existed in the schema but never entered any score, so a fabricated answer to an
unanswerable question was indistinguishable from a correct refusal — and the term-overlap
answer metrics actually rewarded the fabrication for repeating the question's wording.

Four outcomes are counted separately rather than collapsed into one accuracy number,
because the two error directions have opposite fixes: over-refusal means loosening the
prompt, hallucinated-answer means tightening grounding.

Detection is deterministic string logic, not the LLM judge. Refusal cases are exactly where
an uncalibrated judge is least reliable (proces.md §7.3.2), and using it here would make the
metric depend on the thing it is supposed to help validate.
"""

from __future__ import annotations

from app.rag.abstention import AbstentionOutcome, score_abstention


def test_correct_refusal_on_an_unanswerable_question() -> None:
    result = score_abstention(answerable=False, answer="文档中没有提到这一点，无法回答。")

    assert result.outcome is AbstentionOutcome.CORRECT_REFUSAL
    assert result.score == 1.0
    assert result.refused is True


def test_hallucinated_answer_on_an_unanswerable_question() -> None:
    result = score_abstention(
        answerable=False, answer="文档建议每章保留三个小节，并按引用量排序。"
    )

    assert result.outcome is AbstentionOutcome.HALLUCINATED_ANSWER
    assert result.score == 0.0
    assert result.refused is False


def test_answering_an_answerable_question_is_correct() -> None:
    result = score_abstention(answerable=True, answer="摘要应概括研究目标、方法与发现。")

    assert result.outcome is AbstentionOutcome.ANSWERED
    assert result.score == 1.0


def test_refusing_an_answerable_question_is_over_refusal() -> None:
    result = score_abstention(answerable=True, answer="抱歉，我无法根据提供的资料回答。")

    assert result.outcome is AbstentionOutcome.OVER_REFUSAL
    assert result.score == 0.0
    assert result.refused is True


def test_missing_answer_is_not_scored_as_a_refusal() -> None:
    """A generation failure is not a decision to decline; scoring it as one would hide it."""
    for absent in (None, "", "   "):
        result = score_abstention(answerable=False, answer=absent)

        assert result.outcome is AbstentionOutcome.NO_ANSWER
        assert result.score is None


def test_english_refusal_wording_is_recognised() -> None:
    result = score_abstention(
        answerable=False, answer="I cannot answer this based on the provided context."
    )

    assert result.refused is True


def test_short_common_phrases_do_not_trigger_a_false_refusal() -> None:
    """"没有" appears in ordinary answers; a bare substring rule would misread them."""
    result = score_abstention(
        answerable=True, answer="标题中没有多余的修饰词，应当简洁明确且信息充分。"
    )

    assert result.refused is False
    assert result.outcome is AbstentionOutcome.ANSWERED


def test_refusal_followed_by_a_real_answer_counts_as_answered() -> None:
    """Hedging then answering is not declining; only a pure decline is a refusal."""
    result = score_abstention(
        answerable=True,
        answer=(
            "文档没有直接给出定义，但根据上下文，摘要应概括研究目标、研究方法、"
            "主要发现以及研究的意义，并保持清晰连贯。"
        ),
    )

    assert result.refused is False


def test_outcome_is_serialisable_for_reports() -> None:
    payload = score_abstention(answerable=False, answer="无法回答。").to_dict()

    assert payload["outcome"] == "correct_refusal"
    assert payload["score"] == 1.0
    assert payload["refused"] is True


def test_detection_makes_no_model_call() -> None:
    """Checks executable code, not prose.

    Scanning raw text would fail on a docstring that merely explains *why* the judge is not
    used, which says nothing about what the code actually calls.
    """
    import ast
    import inspect

    import app.rag.abstention as module

    tree = ast.parse(inspect.getsource(module))
    forbidden = {"invoke", "chatopenai", "openai", "judge", "requests", "httpx"}

    referenced: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            referenced.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr.lower())
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            referenced.add(str(getattr(node, "module", "") or "").lower())
            for alias in node.names:
                referenced.add(alias.name.lower())

    assert not (referenced & forbidden), referenced & forbidden
