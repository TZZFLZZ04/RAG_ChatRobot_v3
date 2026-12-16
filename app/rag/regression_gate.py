"""Decide whether a candidate run may be released against a frozen baseline.

Three outcomes, not two. "Incomparable" is separate from "regressed" because conflating them
is how a gate becomes actively misleading: if the candidate ran on a different dataset
version, vector backend, embedding model or top_k, then a metric that moved says nothing
about the change under test, and reporting that as a regression sends someone hunting a bug
that is not there. Reporting it as a pass is worse. So the gate refuses.

This is the same confound the project has hit repeatedly and had to untangle by hand: v1->v2
label changes moving recall with retrieval untouched (§5.5), and cross-backend latency numbers
that are not transferable at all (D11). The gate exists so those comparisons cannot be made
silently.

A metric that is absent on either side is `unmeasurable`, never a pass. Reporting "no
regression detected" for a metric nobody computed is the D1 mistake — a missing number
reading as a good number.

Thresholds come from §8.4:
  - quality metrics must not drop by more than 0.02
  - latency must not regress by more than 2 sigma, where sigma is measured across the
    baseline's repeated runs; a single run is not a measurement (§2)
The LLM judge gates nothing here: it failed calibration (§7.3.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any, Iterable, Mapping


# Absolute drop allowed on a quality metric before release is blocked (§8.4).
QUALITY_REGRESSION_TOLERANCE = 0.02

# Config keys that must match for two runs to be comparable at all. Each one changes what the
# metrics mean rather than how good the system is:
#   dataset_version  - different labels, so the denominator differs (§5.5)
#   vector_backend   - latency is not transferable across backends (D11)
#   embedding_model  - a different vector space; recall is not the same measurement
#   milvus_collection / application_collection_id - a different corpus
#   top_k            - changes what "at k" means in every retrieval metric
#   chunk_size / chunk_overlap - changes coverage of every evidence span
COMPARABILITY_KEYS = (
    "measurement_mode",
    "embedding_identity",
    "dataset_version",
    "dataset_sha256",
    "answer_mode",
    "answer_model",
    "endpoint_sha256",
    "max_context_chars",
    "context_max_chunks",
    "vector_backend",
    "embedding_model",
    "milvus_collection",
    "application_collection_id",
    "top_k",
    "chunk_size",
    "chunk_overlap",
    "hybrid_search",
    "rerank",
)


class GateOutcome(str, Enum):
    PASS = "pass"
    REGRESSED = "regressed"
    INCOMPARABLE = "incomparable"
    UNMEASURABLE = "unmeasurable"


@dataclass(frozen=True)
class MetricGate:
    """One gated metric.

    ``higher_is_better`` is explicit rather than inferred from the name: latency and quality
    move in opposite directions, and guessing from a substring would silently invert a gate.
    """

    name: str
    higher_is_better: bool
    tolerance: float | None = None
    # When set, the tolerance is read from the baseline's measured sigma for this metric
    # instead of a fixed number, so the bar reflects observed noise rather than a guess.
    sigma_key: str | None = None
    sigma_multiplier: float = 2.0


QUALITY_GATES: tuple[MetricGate, ...] = (
    MetricGate("evidence_recall_at_k", higher_is_better=True, tolerance=QUALITY_REGRESSION_TOLERANCE),
    MetricGate("retrieval_sufficiency", higher_is_better=True, tolerance=QUALITY_REGRESSION_TOLERANCE),
    MetricGate("evidence_ndcg_at_k", higher_is_better=True, tolerance=QUALITY_REGRESSION_TOLERANCE),
    MetricGate("fact_completeness", higher_is_better=True, tolerance=QUALITY_REGRESSION_TOLERANCE),
    MetricGate("claim_correctness", higher_is_better=True, tolerance=QUALITY_REGRESSION_TOLERANCE),
    MetricGate("groundedness_score", higher_is_better=True, tolerance=QUALITY_REGRESSION_TOLERANCE),
    MetricGate("abstention_accuracy", higher_is_better=True, tolerance=QUALITY_REGRESSION_TOLERANCE),
    # Wrong-source rate is the one quality metric where lower is better.
    MetricGate("wrong_source_rate", higher_is_better=False, tolerance=QUALITY_REGRESSION_TOLERANCE),
)

LATENCY_GATES: tuple[MetricGate, ...] = (
    MetricGate(
        "p95_answer_total_ms",
        higher_is_better=False,
        sigma_key="product_retrieval_answer_p95_ms",
    ),
    MetricGate("p95_retrieval_ms", higher_is_better=False, sigma_key="retrieval_p95_ms"),
)


@dataclass
class MetricVerdict:
    name: str
    outcome: GateOutcome
    baseline: float | None
    candidate: float | None
    delta: float | None
    tolerance: float | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "outcome": self.outcome.value,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "delta": self.delta,
            "tolerance": self.tolerance,
            "detail": self.detail,
        }


@dataclass
class GateResult:
    outcome: GateOutcome
    metrics: list[MetricVerdict] = field(default_factory=list)
    incomparable_keys: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    @property
    def blocked(self) -> bool:
        """Anything other than a clean pass blocks release.

        Unmeasurable blocks too. A gate that waves through metrics nobody computed is not a
        gate — and this project has already shipped one metric that read 0.00 for "no labels"
        (D1), which is the same failure seen from the other side.
        """
        return self.outcome is not GateOutcome.PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "blocked": self.blocked,
            "summary": self.summary,
            "incomparable_keys": list(self.incomparable_keys),
            "metrics": [item.to_dict() for item in self.metrics],
        }


def check_comparability(
    *,
    baseline_config: Mapping[str, Any],
    candidate_config: Mapping[str, Any],
    keys: Iterable[str] = COMPARABILITY_KEYS,
) -> list[dict[str, Any]]:
    """Report every config key whose difference makes the two runs incomparable.

    Historical runs remain viewable. Missing values cannot establish comparability.
    """
    differences: list[dict[str, Any]] = []
    for key in keys:
        baseline_value = baseline_config.get(key)
        candidate_value = candidate_config.get(key)
        if baseline_value in (None, "") or baseline_value != candidate_value or type(baseline_value) is not type(candidate_value):
            differences.append(
                {
                    "key": key,
                    "baseline": baseline_value,
                    "candidate": candidate_value,
                }
            )
    return differences


def valid_number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _resolve_tolerance(
    gate: MetricGate, baseline_sigmas: Mapping[str, float] | None
) -> float | None:
    if gate.tolerance is not None:
        return gate.tolerance
    if gate.sigma_key and baseline_sigmas:
        sigma = baseline_sigmas.get(gate.sigma_key)
        if valid_number(sigma):
            return float(sigma) * gate.sigma_multiplier
    return None


def evaluate_metric(
    gate: MetricGate,
    *,
    baseline_value: float | None,
    candidate_value: float | None,
    baseline_sigmas: Mapping[str, float] | None = None,
) -> MetricVerdict:
    tolerance = _resolve_tolerance(gate, baseline_sigmas)

    if not valid_number(baseline_value):
        baseline_value = None
    if not valid_number(candidate_value):
        candidate_value = None
    if baseline_value is None or candidate_value is None:
        missing = "baseline" if baseline_value is None else "candidate"
        if baseline_value is None and candidate_value is None:
            missing = "both"
        return MetricVerdict(
            name=gate.name,
            outcome=GateOutcome.UNMEASURABLE,
            baseline=baseline_value,
            candidate=candidate_value,
            delta=None,
            tolerance=tolerance,
            detail=f"not recorded on {missing}; a metric nobody computed is not a pass",
        )

    if tolerance is None:
        return MetricVerdict(
            name=gate.name,
            outcome=GateOutcome.UNMEASURABLE,
            baseline=baseline_value,
            candidate=candidate_value,
            delta=round(candidate_value - baseline_value, 6),
            tolerance=None,
            detail=(
                f"no tolerance available: sigma key '{gate.sigma_key}' is absent from the "
                "baseline, and §8.4 sets the latency bar from measured sigma rather than a "
                "guessed percentage"
            ),
        )

    delta = candidate_value - baseline_value
    # Signed so that a negative movement is always "worse", whichever direction is good.
    regression = -delta if gate.higher_is_better else delta

    # §8.4 says "must not drop more than 0.02", so exactly 0.02 passes. In binary floating
    # point that boundary is not representable: 0.9624 - 0.02 leaves a residue of ~1.7e-17,
    # which would block a release on representation error rather than on quality. The epsilon
    # scales with the values involved so it stays a representation margin at any magnitude,
    # and it is far below any movement that could matter.
    epsilon = 1e-9 * max(1.0, abs(baseline_value), abs(candidate_value), abs(tolerance))

    if regression > tolerance + epsilon:
        direction = "dropped" if gate.higher_is_better else "rose"
        return MetricVerdict(
            name=gate.name,
            outcome=GateOutcome.REGRESSED,
            baseline=baseline_value,
            candidate=candidate_value,
            delta=round(delta, 6),
            tolerance=round(tolerance, 6),
            detail=(
                f"{direction} by {abs(delta):.6g}, beyond the allowed {tolerance:.6g}"
            ),
        )

    return MetricVerdict(
        name=gate.name,
        outcome=GateOutcome.PASS,
        baseline=baseline_value,
        candidate=candidate_value,
        delta=round(delta, 6),
        tolerance=round(tolerance, 6),
        detail="within tolerance",
    )


def evaluate_release_gate(
    *,
    baseline_config: Mapping[str, Any],
    candidate_config: Mapping[str, Any],
    baseline_metrics: Mapping[str, float | None],
    candidate_metrics: Mapping[str, float | None],
    baseline_sigmas: Mapping[str, float] | None = None,
    gates: Iterable[MetricGate] = (*QUALITY_GATES, *LATENCY_GATES),
) -> GateResult:
    """Compare a candidate run against a baseline and decide whether it may ship.

    Comparability is checked first and short-circuits: if the two runs are not measuring the
    same thing, no per-metric verdict is produced at all. Emitting deltas alongside "these
    runs are incomparable" would invite reading the deltas anyway.
    """
    differences = check_comparability(
        baseline_config=baseline_config, candidate_config=candidate_config
    )
    if differences:
        changed = ", ".join(item["key"] for item in differences)
        return GateResult(
            outcome=GateOutcome.INCOMPARABLE,
            incomparable_keys=differences,
            summary=(
                f"refusing to compare: {changed} differ, so any metric movement describes a "
                "different measurement rather than a change in quality"
            ),
        )

    verdicts = [
        evaluate_metric(
            gate,
            baseline_value=baseline_metrics.get(gate.name),
            candidate_value=candidate_metrics.get(gate.name),
            baseline_sigmas=baseline_sigmas,
        )
        for gate in gates
    ]

    regressed = [item for item in verdicts if item.outcome is GateOutcome.REGRESSED]
    unmeasurable = [item for item in verdicts if item.outcome is GateOutcome.UNMEASURABLE]

    if regressed:
        outcome = GateOutcome.REGRESSED
        summary = "blocked: " + "; ".join(
            f"{item.name} {item.detail}" for item in regressed
        )
    elif unmeasurable:
        outcome = GateOutcome.UNMEASURABLE
        summary = "blocked: " + "; ".join(
            f"{item.name} {item.detail}" for item in unmeasurable
        )
    else:
        outcome = GateOutcome.PASS
        summary = f"all {len(verdicts)} gated metrics within tolerance"

    return GateResult(outcome=outcome, metrics=verdicts, summary=summary)
