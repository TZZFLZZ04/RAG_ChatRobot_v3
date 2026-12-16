"""Parsing judge responses that are not bare JSON.

A single unparseable response used to abort a whole 31-case run, and the error text did not
include what came back — so the failure was both fatal and undiagnosable. Models wrap JSON
in fences, prefix it with reasoning, or emit trailing commentary; those are recoverable
shapes and must not fail the run. A genuinely absent object still fails, but the raw text is
carried in the message so the next occurrence can be diagnosed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.rag_evaluation_service import RagEvaluationService

VALID_BODY = (
    '"overall_score": 0.8, "groundedness_score": 0.7, "relevance_score": 0.9, '
    '"completeness_score": 0.6, "factual_consistency_score": 0.8, '
    '"strengths": ["a"], "weaknesses": [], "rationale": "r"'
)


def parser() -> RagEvaluationService:
    return RagEvaluationService(retrieval_service=SimpleNamespace(), settings=None)


def parse(raw: str) -> dict:
    return parser()._parse_llm_judge_response(raw)


def test_bare_json_object_parses() -> None:
    assert parse("{" + VALID_BODY + "}")["overall_score"] == 0.8


def test_markdown_fenced_json_parses() -> None:
    assert parse("```json\n{" + VALID_BODY + "}\n```")["overall_score"] == 0.8


def test_unlabelled_fence_parses() -> None:
    assert parse("```\n{" + VALID_BODY + "}\n```")["overall_score"] == 0.8


def test_prose_preamble_before_json_parses() -> None:
    raw = "Here is my evaluation of the answer:\n\n{" + VALID_BODY + "}"

    assert parse(raw)["overall_score"] == 0.8


def test_trailing_commentary_after_json_parses() -> None:
    raw = "{" + VALID_BODY + "}\n\nLet me know if you need more detail."

    assert parse(raw)["overall_score"] == 0.8


def test_reasoning_then_fenced_json_parses() -> None:
    raw = (
        "The answer covers the required facts but omits one detail.\n"
        "```json\n{" + VALID_BODY + "}\n```\n"
        "That is my assessment."
    )

    assert parse(raw)["overall_score"] == 0.8


def test_nested_objects_are_preserved() -> None:
    raw = '{"overall_score": 0.5, "detail": {"missing": ["x"], "extra": {"deep": 1}}}'

    result = parse(raw)

    assert result["detail"]["extra"]["deep"] == 1


def test_object_after_a_json_array_is_found() -> None:
    """A greedy first-brace scan must not be confused by an earlier array."""
    raw = 'Scores: [1, 2, 3]\n{' + VALID_BODY + "}"

    assert parse(raw)["overall_score"] == 0.8


def test_empty_response_raises_with_a_diagnosable_message() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse("")

    assert "empty" in str(excinfo.value).lower()


def test_response_without_any_object_includes_the_raw_text_in_the_error() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse("I cannot evaluate this answer because the context is missing.")

    message = str(excinfo.value)
    assert "cannot evaluate this answer" in message


def test_raw_text_in_the_error_is_truncated_so_logs_stay_readable() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse("no object here " * 400)

    assert len(str(excinfo.value)) < 1200


def test_malformed_object_reports_the_raw_text_rather_than_a_bare_json_error() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse('{"overall_score": 0.8, "unterminated": ')

    assert "unterminated" in str(excinfo.value)
