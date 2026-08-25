"""The calibration set needs mid-quality answers, not just excellent and terrible ones.

The first DeepSeek calibration failed the distribution criterion: all five baselines scored
exactly 1.0, giving single_value_share 50%. Part of that is the judge saturating, but part is
the set itself — five near-perfect answers plus five clearly-bad ones is bimodal by
construction, so satisfying "no single value above 40%" would require the judge to rank
near-perfect answers against each other.

A partially-correct variant per case populates the middle, so the distribution criterion
measures the judge rather than the set's shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

CALIBRATION_PATH = Path("data/evals/judge_calibration_set.json")


@pytest.fixture(scope="module")
def calibration() -> dict:
    if not CALIBRATION_PATH.exists():
        pytest.skip(f"{CALIBRATION_PATH} is not available")
    return json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))


def test_every_case_has_a_baseline_a_partial_and_a_degraded_variant(calibration: dict) -> None:
    for case in calibration["cases"]:
        assert case.get("baseline_answer"), case["case_id"]
        assert case.get("partial", {}).get("answer"), case["case_id"]
        assert case.get("degraded", {}).get("answer"), case["case_id"]


def test_three_variants_per_case_gives_at_least_fifteen_samples(calibration: dict) -> None:
    """Ten samples was too few to estimate agreement or spread stably."""
    sample_count = len(calibration["cases"]) * 3

    assert sample_count >= 15


def test_partial_variants_are_distinct_from_both_other_variants(calibration: dict) -> None:
    for case in calibration["cases"]:
        answers = {
            case["baseline_answer"].strip(),
            case["partial"]["answer"].strip(),
            case["degraded"]["answer"].strip(),
        }
        assert len(answers) == 3, case["case_id"]


def test_partial_variants_declare_what_they_are_missing(calibration: dict) -> None:
    """Without a stated shortcoming a 'partial' answer cannot be scored consistently."""
    for case in calibration["cases"]:
        assert case["partial"].get("why_weaker"), case["case_id"]


def test_all_five_degradation_kinds_remain_covered(calibration: dict) -> None:
    from app.rag.judge_calibration import DEGRADATION_KINDS

    kinds = {case["degraded"]["kind"] for case in calibration["cases"]}

    assert kinds == set(DEGRADATION_KINDS)


def test_partial_variants_are_labelled_as_a_single_kind(calibration: dict) -> None:
    kinds = {case["partial"].get("kind") for case in calibration["cases"]}

    assert kinds == {"partially_complete"}


def test_human_scores_rank_the_baseline_at_or_above_every_variant(calibration: dict) -> None:
    """The baseline is the best answer by construction, so nothing may outrank it.

    Deliberately does NOT require partial >= degraded. An answer that covers everything the
    question asks and then adds invented detail can legitimately score above one that
    answers incompletely: the reader still gets the requested content from the first. That
    ordering is a scoring judgement, not an error, and the gate does not depend on it.
    """
    for case in calibration["cases"]:
        baseline = case.get("baseline_human_score")
        variants = (case["partial"].get("human_score"), case["degraded"].get("human_score"))
        if baseline is None or any(score is None for score in variants):
            continue
        for score in variants:
            assert baseline >= score, case["case_id"]


def test_human_scores_span_a_range_rather_than_collapsing_to_one_value(
    calibration: dict,
) -> None:
    """A reference scale with no spread cannot detect a judge that has none either."""
    scores = [
        score
        for case in calibration["cases"]
        for score in (
            case.get("baseline_human_score"),
            case["partial"].get("human_score"),
            case["degraded"].get("human_score"),
        )
        if score is not None
    ]
    if len(scores) < 3:
        pytest.skip("not enough human scores yet")

    assert len(set(scores)) >= 4, sorted(set(scores))
