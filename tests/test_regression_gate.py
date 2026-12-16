"""Tests for the release gate.

The gate's own logic is fully deterministic, so it is tested exhaustively here with synthetic
reports. The pipeline it gates is not: retrieval needs a live Milvus and an embedding endpoint,
and answer metrics need an LLM. Those runs happen where that infrastructure exists; what CI can
and must verify is that the decision function blocks and passes correctly given known inputs.

The property under most scrutiny is that "incomparable" is a distinct outcome from "regressed".
Conflating them is how a gate becomes worse than no gate — it either sends someone chasing a
regression that is an artefact of a changed dataset version, or waves through a real one.
"""

from __future__ import annotations

import pytest

from app.rag.regression_gate import (
    COMPARABILITY_KEYS,
    LATENCY_GATES,
    QUALITY_GATES,
    QUALITY_REGRESSION_TOLERANCE,
    GateOutcome,
    MetricGate,
    check_comparability,
    evaluate_metric,
    evaluate_release_gate,
)

CONFIG = {
    "measurement_mode": "end_to_end",
    "embedding_identity": {"provider": "cloud", "model": "nvidia/nemotron-3-embed-1b:free"},
    "dataset_sha256": "a" * 64,
    "answer_model": "answer",
    "endpoint_sha256": "b" * 64,
    "answer_mode": "generate",
    "max_context_chars": 8000,
    "context_max_chunks": 12,
    "dataset_version": "2026-08-25-evidence-v3",
    "vector_backend": "milvus",
    "embedding_model": "nvidia/nemotron-3-embed-1b:free",
    "milvus_collection": "chatrobot_documents_nemotron_2048",
    "application_collection_id": "c89481cd",
    "top_k": 20,
    "chunk_size": 500,
    "chunk_overlap": 80,
    "hybrid_search": True,
    "rerank": True,
}

BASELINE_METRICS = {
    "evidence_recall_at_k": 0.9624,
    "retrieval_sufficiency": 0.9677,
    "evidence_ndcg_at_k": 0.9000,
    "fact_completeness": 0.9871,
    "claim_correctness": 1.0,
    "groundedness_score": 0.5155,
    "abstention_accuracy": 1.0,
    "wrong_source_rate": 0.1726,
    "p95_answer_total_ms": 9942.0,
    "p95_retrieval_ms": 6486.0,
}

SIGMAS = {"product_retrieval_answer_p95_ms": 500.0, "retrieval_p95_ms": 400.0}


def test_an_unchanged_run_passes() -> None:
    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=dict(BASELINE_METRICS),
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.PASS
    assert result.blocked is False


def test_a_quality_drop_beyond_tolerance_blocks() -> None:
    candidate = dict(BASELINE_METRICS)
    candidate["evidence_recall_at_k"] -= 0.03

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.REGRESSED
    assert result.blocked is True
    assert "evidence_recall_at_k" in result.summary


def test_a_quality_drop_within_tolerance_passes() -> None:
    """§8.4 allows 0.02; the gate must not be stricter than the spec it implements."""
    candidate = dict(BASELINE_METRICS)
    candidate["evidence_recall_at_k"] -= 0.015

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.PASS


def test_the_tolerance_boundary_is_not_a_regression() -> None:
    """Exactly at the limit passes: the spec says "must not drop more than 0.02"."""
    candidate = dict(BASELINE_METRICS)
    candidate["evidence_recall_at_k"] -= QUALITY_REGRESSION_TOLERANCE

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.PASS


def test_the_boundary_epsilon_cannot_mask_a_real_regression() -> None:
    """The epsilon exists for float representation error, not as slack in the threshold.

    Without this, "make the boundary case pass" could be satisfied by widening the tolerance,
    which would quietly raise the bar for every gate.
    """
    gate = MetricGate("evidence_recall_at_k", higher_is_better=True, tolerance=0.02)

    # One part in ten million past the limit is still a regression.
    verdict = evaluate_metric(
        gate, baseline_value=0.9624, candidate_value=0.9624 - 0.0200001
    )

    assert verdict.outcome is GateOutcome.REGRESSED


def test_an_improvement_never_blocks() -> None:
    candidate = {name: value + 0.2 for name, value in BASELINE_METRICS.items()}
    # wrong_source_rate is lower-is-better, so raising it would be a regression; drop it.
    candidate["wrong_source_rate"] = BASELINE_METRICS["wrong_source_rate"] - 0.1
    candidate["p95_answer_total_ms"] = 100.0
    candidate["p95_retrieval_ms"] = 100.0

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.PASS


def test_a_rising_wrong_source_rate_is_a_regression() -> None:
    """The one quality metric where lower is better; an inverted gate would miss this."""
    candidate = dict(BASELINE_METRICS)
    candidate["wrong_source_rate"] += 0.05

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.REGRESSED
    assert "wrong_source_rate" in result.summary


@pytest.mark.parametrize("key", COMPARABILITY_KEYS)
def test_any_config_difference_makes_the_runs_incomparable(key: str) -> None:
    """The load-bearing property, checked for every key rather than a representative one."""
    candidate_config = dict(CONFIG)
    current = candidate_config.get(key)
    candidate_config[key] = "changed" if not isinstance(current, (int, float)) else 999

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=candidate_config,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=dict(BASELINE_METRICS),
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.INCOMPARABLE
    assert result.blocked is True
    assert [item["key"] for item in result.incomparable_keys] == [key]


def test_incomparable_runs_report_no_metric_deltas() -> None:
    """Emitting deltas beside "incomparable" would invite reading the deltas anyway."""
    candidate_config = dict(CONFIG)
    candidate_config["dataset_version"] = "2026-08-25-evidence-v2"

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=candidate_config,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=dict(BASELINE_METRICS),
        baseline_sigmas=SIGMAS,
    )

    assert result.metrics == []


def test_a_changed_dataset_version_is_not_reported_as_a_regression() -> None:
    """The concrete confound: v2->v3 moved span-pool recall with retrieval untouched (§5.5).

    A gate that called that a regression would send someone hunting a retrieval bug that does
    not exist.
    """
    candidate_config = dict(CONFIG)
    candidate_config["dataset_version"] = "2026-08-25-evidence-v2"
    candidate = dict(BASELINE_METRICS)
    candidate["evidence_recall_at_k"] = 0.80  # a big apparent drop

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=candidate_config,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.INCOMPARABLE
    assert result.outcome is not GateOutcome.REGRESSED


def test_cross_backend_comparison_is_refused() -> None:
    """D11: latency numbers are not transferable between Milvus and FAISS."""
    candidate_config = dict(CONFIG)
    candidate_config["vector_backend"] = "faiss"

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=candidate_config,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=dict(BASELINE_METRICS),
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.INCOMPARABLE


def test_a_missing_candidate_metric_blocks_rather_than_passes() -> None:
    """A metric nobody computed is not a pass.

    This is the D1 mistake from the other side: there, a missing label was reported as 0.00 and
    read as a score; here, a missing metric would be reported as "no regression" and read as
    evidence of safety.
    """
    candidate = dict(BASELINE_METRICS)
    del candidate["fact_completeness"]

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.UNMEASURABLE
    assert result.blocked is True
    assert "fact_completeness" in result.summary


def test_a_none_valued_metric_is_unmeasurable_not_zero() -> None:
    """claim_correctness is None when a case names no forbidden claims (§5.2)."""
    candidate = dict(BASELINE_METRICS)
    candidate["claim_correctness"] = None

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.UNMEASURABLE


def test_a_regression_outranks_an_unmeasurable_metric_in_the_summary() -> None:
    """Both block, but the summary must lead with the actionable failure."""
    candidate = dict(BASELINE_METRICS)
    candidate["evidence_recall_at_k"] -= 0.05
    del candidate["abstention_accuracy"]

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
    )

    assert result.outcome is GateOutcome.REGRESSED
    assert "evidence_recall_at_k" in result.summary


def test_a_latency_gate_without_a_baseline_sigma_is_unmeasurable() -> None:
    """§8.4 sets the latency bar from measured sigma; without it there is no bar to apply.

    Falling back to a guessed percentage is exactly what §8.4 replaced, because 20% was far
    below the observed 3.2x run-to-run spread and the conclusion was unfalsifiable.
    """
    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=dict(BASELINE_METRICS),
        baseline_sigmas=None,
        gates=LATENCY_GATES,
    )

    assert result.outcome is GateOutcome.UNMEASURABLE


def test_latency_regression_uses_two_sigma_from_the_baseline() -> None:
    candidate = dict(BASELINE_METRICS)
    # sigma is 500ms, so 2 sigma is 1000ms; 1500ms over is a regression.
    candidate["p95_answer_total_ms"] += 1500.0

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
        gates=LATENCY_GATES,
    )

    assert result.outcome is GateOutcome.REGRESSED


def test_latency_movement_inside_two_sigma_is_noise_not_regression() -> None:
    """The §8.4 lesson: a movement smaller than run-to-run spread is not a finding."""
    candidate = dict(BASELINE_METRICS)
    candidate["p95_answer_total_ms"] += 800.0  # below 2 sigma = 1000ms

    result = evaluate_release_gate(
        baseline_config=CONFIG,
        candidate_config=CONFIG,
        baseline_metrics=BASELINE_METRICS,
        candidate_metrics=candidate,
        baseline_sigmas=SIGMAS,
        gates=LATENCY_GATES,
    )

    assert result.outcome is GateOutcome.PASS


def test_the_judge_is_not_a_gated_metric() -> None:
    """§7.3.2: the judge failed calibration and must not gate anything."""
    gated = {gate.name for gate in (*QUALITY_GATES, *LATENCY_GATES)}

    assert not any("judge" in name for name in gated)


def test_every_gate_declares_its_direction_explicitly() -> None:
    """Inferring direction from the metric name would silently invert a gate."""
    for gate in (*QUALITY_GATES, *LATENCY_GATES):
        assert isinstance(gate.higher_is_better, bool)
        # Each gate needs a bar from somewhere: a fixed tolerance or a baseline sigma.
        assert gate.tolerance is not None or gate.sigma_key is not None, gate.name


def test_keys_absent_from_both_sides_are_incomparable() -> None:
    """Missing metadata on both sides cannot establish comparability."""
    trimmed = {key: value for key, value in CONFIG.items() if key != "dataset_version"}

    differences = check_comparability(baseline_config=trimmed, candidate_config=dict(trimmed))

    assert [d["key"] for d in differences] == ["dataset_version"]


def test_a_key_present_on_only_one_side_is_a_difference() -> None:
    """Which value applied to the other run is then unknown, so the comparison is unsafe."""
    trimmed = {key: value for key, value in CONFIG.items() if key != "top_k"}

    differences = check_comparability(baseline_config=trimmed, candidate_config=CONFIG)

    assert [item["key"] for item in differences] == ["top_k"]


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1, None])
def test_latency_requires_finite_nonnegative_value_and_sigma(value):
    gate = LATENCY_GATES[0]
    for candidate, sigma in ((value, 1), (1, value)):
        result = evaluate_metric(gate, baseline_value=1, candidate_value=candidate,
                                 baseline_sigmas={gate.sigma_key: sigma})
        assert result.outcome == GateOutcome.UNMEASURABLE
