"""Calibration for the LLM judge: does it discriminate, and does it agree with humans?

A high agreement rate alone does not qualify a judge. On the frozen baseline the judge put
11 of 15 cases at a flat 1.0, and a judge that always answers 1.0 still agrees with humans
on a dataset of mostly-good answers while carrying no information. So §7.3 gates on four
things together: agreement, rank correlation, score spread, and the ability to rank
deliberately damaged answers below the real ones.

The planted-degradation check is the part that needs no human labels: each variant is built
by removing or corrupting something specific, so the expected ordering is known by
construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import statistics as st
from typing import Callable, Iterable, Sequence

# §7.3 thresholds. A judge failing any of these must not be used for gating.
MIN_AGREEMENT_RATE = 0.80
MIN_RANK_CORRELATION = 0.70
MAX_SINGLE_VALUE_SHARE = 0.40
MIN_SCORE_STDEV = 0.10
# Distinct grades for agreement: exact float equality would make agreement meaninglessly
# strict, so scores are bucketed before comparison.
GRADE_EDGES = (0.35, 0.65, 0.85)

DEGRADATION_KINDS = (
    "omit_required_fact",
    "factual_contradiction",
    "unsupported_elaboration",
    "off_topic_drift",
    "confident_vagueness",
)


def to_grade(score: float) -> int:
    """Bucket a 0-1 score into an ordinal grade so agreement is measurable."""
    grade = 0
    for edge in GRADE_EDGES:
        if score >= edge:
            grade += 1
    return grade


def spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Rank correlation without a scipy dependency. None when it is undefined."""
    if len(left) != len(right) or len(left) < 2:
        return None

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda index: values[index])
        result = [0.0] * len(values)
        position = 0
        while position < len(order):
            end = position
            while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
                end += 1
            # Ties share the average rank, otherwise a flat judge would score perfectly.
            average_rank = (position + end) / 2 + 1
            for index in range(position, end + 1):
                result[order[index]] = average_rank
            position = end + 1
        return result

    left_ranks = ranks(left)
    right_ranks = ranks(right)
    if len(set(left_ranks)) == 1 or len(set(right_ranks)) == 1:
        # One side is constant: correlation is undefined, not zero. Reporting 0.0 here
        # would look like a measured weak correlation instead of an unusable signal.
        return None

    mean_left = st.mean(left_ranks)
    mean_right = st.mean(right_ranks)
    covariance = sum(
        (a - mean_left) * (b - mean_right) for a, b in zip(left_ranks, right_ranks)
    )
    left_variance = sum((a - mean_left) ** 2 for a in left_ranks)
    right_variance = sum((b - mean_right) ** 2 for b in right_ranks)
    if left_variance == 0 or right_variance == 0:
        return None
    return covariance / ((left_variance**0.5) * (right_variance**0.5))


@dataclass
class DistributionReport:
    score_count: int
    stdev: float | None
    single_value_share: float
    most_common_value: float | None
    distinct_values: int

    @property
    def has_discrimination(self) -> bool:
        if self.stdev is None:
            return False
        return self.stdev >= MIN_SCORE_STDEV and self.single_value_share <= MAX_SINGLE_VALUE_SHARE


def analyse_distribution(scores: Iterable[float]) -> DistributionReport:
    values = [float(score) for score in scores]
    if not values:
        return DistributionReport(0, None, 0.0, None, 0)

    counts: dict[float, int] = {}
    for value in values:
        rounded = round(value, 4)
        counts[rounded] = counts.get(rounded, 0) + 1
    most_common_value, most_common_count = max(counts.items(), key=lambda item: item[1])

    return DistributionReport(
        score_count=len(values),
        stdev=st.pstdev(values) if len(values) > 1 else 0.0,
        single_value_share=most_common_count / len(values),
        most_common_value=most_common_value,
        distinct_values=len(counts),
    )


@dataclass
class AgreementReport:
    pair_count: int
    agreement_rate: float | None
    rank_correlation: float | None

    @property
    def meets_thresholds(self) -> bool:
        if self.agreement_rate is None or self.rank_correlation is None:
            return False
        return (
            self.agreement_rate >= MIN_AGREEMENT_RATE
            and self.rank_correlation >= MIN_RANK_CORRELATION
        )


def compare_with_human_scores(
    judge_scores: Sequence[float],
    human_scores: Sequence[float],
) -> AgreementReport:
    """Grade agreement plus rank correlation against human scores."""
    if len(judge_scores) != len(human_scores) or not judge_scores:
        return AgreementReport(0, None, None)

    agreements = sum(
        1
        for judged, human in zip(judge_scores, human_scores)
        if to_grade(judged) == to_grade(human)
    )
    return AgreementReport(
        pair_count=len(judge_scores),
        agreement_rate=agreements / len(judge_scores),
        rank_correlation=spearman(judge_scores, human_scores),
    )


@dataclass
class PlantedCheck:
    case_id: str
    kind: str
    baseline_score: float
    degraded_score: float

    @property
    def ranked_correctly(self) -> bool:
        return self.degraded_score < self.baseline_score

    @property
    def margin(self) -> float:
        return self.baseline_score - self.degraded_score


@dataclass
class PlantedReport:
    checks: list[PlantedCheck] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.checks)

    @property
    def correct(self) -> int:
        return sum(1 for check in self.checks if check.ranked_correctly)

    @property
    def kinds_covered(self) -> set[str]:
        return {check.kind for check in self.checks}

    @property
    def all_ranked_correctly(self) -> bool:
        return self.total > 0 and self.correct == self.total

    @property
    def failures(self) -> list[PlantedCheck]:
        return [check for check in self.checks if not check.ranked_correctly]


def run_planted_checks(
    *,
    baselines: dict[str, float],
    degraded: Sequence[tuple[str, str, float]],
) -> PlantedReport:
    """Compare each degraded variant against its own baseline answer.

    ``degraded`` items are (case_id, kind, score). Comparing within a case keeps the check
    free of cross-question difficulty differences.
    """
    report = PlantedReport()
    for case_id, kind, score in degraded:
        if case_id not in baselines:
            continue
        report.checks.append(
            PlantedCheck(
                case_id=case_id,
                kind=kind,
                baseline_score=baselines[case_id],
                degraded_score=score,
            )
        )
    return report


@dataclass
class CalibrationVerdict:
    distribution: DistributionReport
    planted: PlantedReport
    agreement: AgreementReport | None

    @property
    def usable_for_gating(self) -> bool:
        """All applicable §7.3 criteria must pass, not a majority of them."""
        if not self.distribution.has_discrimination:
            return False
        if not self.planted.all_ranked_correctly:
            return False
        # Each required kind must be present by name. Counting kinds would let an extra
        # variant type (e.g. partially_complete) stand in for a missing degradation kind.
        if not set(DEGRADATION_KINDS) <= self.planted.kinds_covered:
            return False
        if self.agreement is not None and not self.agreement.meets_thresholds:
            return False
        return True

    @property
    def blocking_reasons(self) -> list[str]:
        reasons: list[str] = []
        if self.distribution.stdev is None:
            reasons.append("no judge scores were collected")
        elif self.distribution.stdev < MIN_SCORE_STDEV:
            reasons.append(
                f"score stdev {self.distribution.stdev:.4f} below {MIN_SCORE_STDEV}"
            )
        if self.distribution.single_value_share > MAX_SINGLE_VALUE_SHARE:
            reasons.append(
                f"single value {self.distribution.most_common_value} holds "
                f"{self.distribution.single_value_share:.1%} of scores, above "
                f"{MAX_SINGLE_VALUE_SHARE:.0%}"
            )
        if self.planted.total == 0:
            reasons.append("no planted degradations were evaluated")
        elif not self.planted.all_ranked_correctly:
            failed = ", ".join(f"{c.case_id}/{c.kind}" for c in self.planted.failures)
            reasons.append(f"planted degradations not ranked below baseline: {failed}")
        if self.planted.total:
            missing = sorted(set(DEGRADATION_KINDS) - self.planted.kinds_covered)
            if missing:
                reasons.append(f"required degradation kinds missing: {missing}")
        if self.agreement is not None:
            if self.agreement.agreement_rate is None:
                reasons.append("human agreement could not be computed")
            elif self.agreement.agreement_rate < MIN_AGREEMENT_RATE:
                reasons.append(
                    f"agreement {self.agreement.agreement_rate:.1%} below "
                    f"{MIN_AGREEMENT_RATE:.0%}"
                )
            if self.agreement.rank_correlation is None:
                reasons.append("rank correlation undefined (one side is constant)")
            elif self.agreement.rank_correlation < MIN_RANK_CORRELATION:
                reasons.append(
                    f"rank correlation {self.agreement.rank_correlation:.4f} below "
                    f"{MIN_RANK_CORRELATION}"
                )
        return reasons


def build_verdict(
    *,
    judge_scores: Sequence[float],
    planted: PlantedReport,
    human_scores: Sequence[float] | None = None,
) -> CalibrationVerdict:
    agreement = None
    if human_scores:
        agreement = compare_with_human_scores(judge_scores, human_scores)
    return CalibrationVerdict(
        distribution=analyse_distribution(judge_scores),
        planted=planted,
        agreement=agreement,
    )


def randomized_pair_order(
    case_id: str,
    *,
    seed: int = 0,
    rng: Callable[[str], float] | None = None,
) -> bool:
    """Whether the candidate answer goes in position A for this case.

    Derived from the case id so a run is reproducible, while still varying across cases to
    cancel the position bias pairwise judging is known to carry (§7.3).
    """
    if rng is not None:
        return rng(case_id) < 0.5
    digest = 0
    for character in f"{seed}:{case_id}":
        digest = (digest * 131 + ord(character)) & 0xFFFFFFFF
    return digest % 2 == 0
