"""Calibration gating: a judge must discriminate, not merely agree.

The frozen baseline's judge scored 11 of 15 cases at a flat 1.0 while the deterministic
groundedness was 0.53. Such a judge still agrees with humans on a mostly-good dataset, so
agreement alone cannot qualify it (proces.md §7.3).
"""

from __future__ import annotations

import pytest

from app.rag.judge_calibration import (
    MAX_SINGLE_VALUE_SHARE,
    MIN_SCORE_STDEV,
    analyse_distribution,
    build_verdict,
    compare_with_human_scores,
    randomized_pair_order,
    run_planted_checks,
    spearman,
    to_grade,
)

ALL_KINDS = (
    "omit_required_fact",
    "factual_contradiction",
    "unsupported_elaboration",
    "off_topic_drift",
    "confident_vagueness",
)


def full_planted(margin: float = 0.3):
    return run_planted_checks(
        baselines={f"case-{i}": 0.8 for i in range(len(ALL_KINDS))},
        degraded=[(f"case-{i}", kind, 0.8 - margin) for i, kind in enumerate(ALL_KINDS)],
    )


def test_saturated_judge_is_rejected_despite_perfect_agreement() -> None:
    """The exact failure mode observed on the frozen baseline."""
    judge = [1.0] * 15
    human = [1.0] * 15

    verdict = build_verdict(judge_scores=judge, planted=full_planted(), human_scores=human)

    assert verdict.agreement.agreement_rate == 1.0
    assert verdict.distribution.has_discrimination is False
    assert verdict.usable_for_gating is False
    assert any("stdev" in reason for reason in verdict.blocking_reasons)


def test_single_value_dominance_blocks_even_with_adequate_stdev() -> None:
    # 0.9 holds 60% of the scores; spread comes from a few outliers.
    judge = [0.9] * 6 + [0.2, 0.3, 0.1, 0.95]

    report = analyse_distribution(judge)

    assert report.stdev is not None and report.stdev >= MIN_SCORE_STDEV
    assert report.single_value_share > MAX_SINGLE_VALUE_SHARE
    assert report.has_discrimination is False


def test_spread_judge_with_good_agreement_is_usable() -> None:
    judge = [0.95, 0.9, 0.8, 0.55, 0.5, 0.3, 0.2, 0.1]
    human = [0.9, 0.85, 0.75, 0.6, 0.45, 0.35, 0.25, 0.05]

    verdict = build_verdict(judge_scores=judge, planted=full_planted(), human_scores=human)

    assert verdict.distribution.has_discrimination is True
    assert verdict.agreement.meets_thresholds is True
    assert verdict.usable_for_gating is True
    assert verdict.blocking_reasons == []


def test_planted_degradation_ranked_above_baseline_blocks_calibration() -> None:
    planted = run_planted_checks(
        baselines={"case-0": 0.6},
        degraded=[("case-0", "omit_required_fact", 0.9)],
    )

    assert planted.all_ranked_correctly is False
    assert planted.failures[0].case_id == "case-0"

    verdict = build_verdict(judge_scores=[0.9, 0.6, 0.2, 0.4], planted=planted)
    assert verdict.usable_for_gating is False
    assert any("planted" in reason for reason in verdict.blocking_reasons)


def test_extra_variant_kinds_do_not_substitute_for_a_missing_degradation_kind() -> None:
    """Counting kinds is not enough: the five required kinds must each be present.

    Adding partially_complete variants raises the kind count, which would let a missing
    degradation kind slip through a count-only check.
    """
    kinds = list(ALL_KINDS[:4]) + ["partially_complete", "partially_complete"]
    planted = run_planted_checks(
        baselines={f"case-{i}": 0.8 for i in range(len(kinds))},
        degraded=[(f"case-{i}", kind, 0.4) for i, kind in enumerate(kinds)],
    )

    verdict = build_verdict(judge_scores=[0.9, 0.7, 0.5, 0.3, 0.1, 0.8], planted=planted)

    assert len(planted.kinds_covered) >= 5
    assert verdict.usable_for_gating is False
    assert any("missing" in reason for reason in verdict.blocking_reasons)


def test_partial_variants_alongside_all_degradation_kinds_are_accepted() -> None:
    kinds = list(ALL_KINDS) + ["partially_complete"]
    planted = run_planted_checks(
        baselines={f"case-{i}": 0.9 for i in range(len(kinds))},
        degraded=[(f"case-{i}", kind, 0.4) for i, kind in enumerate(kinds)],
    )

    verdict = build_verdict(judge_scores=[0.95, 0.8, 0.7, 0.5, 0.3, 0.1], planted=planted)

    assert verdict.usable_for_gating is True


def test_fewer_than_five_degradation_kinds_blocks_calibration() -> None:
    planted = run_planted_checks(
        baselines={"case-0": 0.8, "case-1": 0.8},
        degraded=[
            ("case-0", "omit_required_fact", 0.4),
            ("case-1", "factual_contradiction", 0.3),
        ],
    )

    verdict = build_verdict(judge_scores=[0.8, 0.4, 0.3, 0.6], planted=planted)

    assert planted.all_ranked_correctly is True
    assert verdict.usable_for_gating is False
    assert any("degradation kinds" in reason for reason in verdict.blocking_reasons)


def test_verdict_without_human_scores_still_gates_on_discrimination_and_planting() -> None:
    """Human labels may be unavailable; the objective checks must still apply."""
    verdict = build_verdict(
        judge_scores=[0.9, 0.7, 0.5, 0.3, 0.1], planted=full_planted(), human_scores=None
    )

    assert verdict.agreement is None
    assert verdict.usable_for_gating is True


def test_constant_judge_yields_undefined_rather_than_zero_correlation() -> None:
    """A flat judge has no correlation to report; 0.0 would look like a real measurement."""
    assert spearman([1.0, 1.0, 1.0], [0.2, 0.5, 0.9]) is None


def test_spearman_detects_perfect_and_inverse_orderings() -> None:
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_handles_ties_without_crediting_a_flat_judge() -> None:
    correlation = spearman([0.5, 0.5, 0.9, 0.1], [0.4, 0.6, 0.95, 0.05])

    assert correlation is not None
    assert 0.0 < correlation < 1.0


def test_grade_bucketing_makes_agreement_measurable() -> None:
    assert to_grade(0.05) == 0
    assert to_grade(0.5) == 1
    assert to_grade(0.7) == 2
    assert to_grade(0.95) == 3
    # Near-identical scores must not be counted as disagreement.
    assert to_grade(0.86) == to_grade(0.99)


def test_agreement_rejects_mismatched_input_lengths() -> None:
    report = compare_with_human_scores([0.9, 0.8], [0.9])

    assert report.pair_count == 0
    assert report.agreement_rate is None


def test_pair_order_is_reproducible_and_varies_across_cases() -> None:
    first = randomized_pair_order("case-1")
    assert randomized_pair_order("case-1") is first

    orders = [randomized_pair_order(f"case-{i}") for i in range(20)]
    # Both positions must occur, otherwise position bias is not cancelled at all.
    assert set(orders) == {True, False}


def test_pair_order_seed_changes_the_assignment() -> None:
    orders_a = [randomized_pair_order(f"case-{i}", seed=0) for i in range(20)]
    orders_b = [randomized_pair_order(f"case-{i}", seed=7) for i in range(20)]

    assert orders_a != orders_b


def test_empty_score_set_is_not_reported_as_discriminating() -> None:
    report = analyse_distribution([])

    assert report.score_count == 0
    assert report.has_discrimination is False
