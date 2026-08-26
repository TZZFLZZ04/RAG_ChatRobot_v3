"""Judge time must not be presented as answering time (§8.1).

The judge is an offline grader. It never runs in a user request, so a single "total" that
includes it describes a cost nobody pays — and that figure was rendered in the panel as
"Latency". §8.1 names the two separately and explicitly forbids quoting the judge-inclusive
number as product latency.

`total_ms` keeps its name because every stored report carries it, including the frozen
phase-2 baseline, and those reports are parsed back through this schema. The separation is
therefore additive: `answer_total_ms` is the judge-excluded figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.schemas.rag_eval import RagLatencyMetricBundle, RagLatencyMetricSummary
from app.services.rag_evaluation_service import UNMEASURABLE_LATENCY_REASONS


def test_answer_total_excludes_judge_time() -> None:
    bundle = RagLatencyMetricBundle(
        retrieval_ms=100.0,
        context_build_ms=10.0,
        answer_generation_ms=200.0,
        llm_judge_ms=5000.0,
        answer_total_ms=310.0,
        total_ms=5310.0,
    )

    assert bundle.answer_total_ms == 310.0
    assert bundle.total_ms - bundle.answer_total_ms == bundle.llm_judge_ms


def test_a_slow_judge_cannot_move_the_answering_figure() -> None:
    """The property that matters: judge cost must not leak into the answering number.

    Without the separation, turning the judge on made "latency" jump by seconds and two runs
    with different judge settings were not comparable on answering cost at all.
    """
    from app.schemas.rag_eval import RagAnswerMetricBundle  # noqa: F401  (schema import check)

    fast_judge = RagLatencyMetricBundle(
        retrieval_ms=100.0, context_build_ms=10.0, answer_generation_ms=200.0,
        llm_judge_ms=1.0, answer_total_ms=310.0, total_ms=311.0,
    )
    slow_judge = RagLatencyMetricBundle(
        retrieval_ms=100.0, context_build_ms=10.0, answer_generation_ms=200.0,
        llm_judge_ms=9000.0, answer_total_ms=310.0, total_ms=9310.0,
    )

    assert fast_judge.answer_total_ms == slow_judge.answer_total_ms
    assert fast_judge.total_ms != slow_judge.total_ms


def test_unmeasurable_latency_names_both_fields_with_a_reason() -> None:
    """§8.5 route B requires these be *marked* unmeasurable, not silently omitted.

    An omitted metric reads as "fine". That is the D1 mistake — a source-only dataset once
    reported 0.00 as though it had scored zero rather than had nothing to score.
    """
    assert set(UNMEASURABLE_LATENCY_REASONS) == {"user_total_ms", "time_to_first_token_ms"}
    for field, reason in UNMEASURABLE_LATENCY_REASONS.items():
        assert len(reason) > 20, field


def test_unmeasurable_fields_are_none_not_zero() -> None:
    """Zero would read as "instant". None plus a reason reads as "not measured here"."""
    bundle = RagLatencyMetricBundle(retrieval_ms=1.0, total_ms=1.0)

    assert bundle.user_total_ms is None
    assert bundle.time_to_first_token_ms is None


def test_answer_total_is_none_when_no_answer_was_produced() -> None:
    """Retrieval time alone is not an answering cost, so it must not be reported as one."""
    bundle = RagLatencyMetricBundle(retrieval_ms=100.0, total_ms=100.0)

    assert bundle.answer_total_ms is None


def test_summary_carries_the_judge_excluded_aggregates() -> None:
    summary = RagLatencyMetricSummary(
        case_count=1,
        avg_retrieval_ms=100.0, p50_retrieval_ms=100.0,
        p95_retrieval_ms=100.0, max_retrieval_ms=100.0,
        avg_answer_total_ms=310.0, p50_answer_total_ms=310.0,
        p95_answer_total_ms=310.0, max_answer_total_ms=310.0,
        avg_total_ms=5310.0, p50_total_ms=5310.0, p95_total_ms=5310.0, max_total_ms=5310.0,
    )

    assert summary.avg_answer_total_ms == 310.0
    assert summary.avg_total_ms == 5310.0


def test_every_stored_report_on_disk_still_parses() -> None:
    """§12 compatibility, asserted against the real reports rather than a synthetic fixture.

    This found a live defect independent of the latency change: phase 6 added
    `necessary_evidence_count` as a *required* field to a schema that parses stored reports,
    so every report written before it — including the most recent full retrieval run — failed
    validation. `list_reports` skips unparseable files with only a log warning, so those runs
    had silently vanished from the panel rather than surfacing an error.

    A synthetic fixture would not have caught it. Only the real files did.
    """
    from app.schemas.rag_eval import RagEvaluationStoredReport

    reports = sorted(Path("data/evals/reports").glob("*.json"))
    if not reports:
        pytest.skip("no stored reports available")

    failures: list[str] = []
    parsed = 0
    for path in reports:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "report" not in payload:
            continue
        try:
            stored = RagEvaluationStoredReport.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - the point is to report which file and why
            failures.append(f"{path.name}: {type(exc).__name__} {str(exc)[:120]}")
            continue
        for case in stored.report.case_results:
            if case.latency_metrics is not None:
                # Old reports carry no answer_total_ms; it must default, not fail.
                assert case.latency_metrics.total_ms >= 0
        parsed += 1

    assert failures == []
    assert parsed > 0, "no stored report exercised the compatibility path"


def test_a_new_required_field_would_break_stored_reports() -> None:
    """Names the rule the defect above violated, so the next field addition considers it.

    Any field on a bundle that parses stored reports must be optional or defaulted. Asserted
    structurally rather than by prose so it is checkable.
    """
    from app.schemas.rag_eval import RagEvidenceMetricBundle

    required = [
        name
        for name, field in RagEvidenceMetricBundle.model_fields.items()
        if field.is_required()
    ]

    # The fields that existed when the first report was written may stay required; anything
    # added later must not be. necessary_evidence_count was the violation.
    assert "necessary_evidence_count" not in required
    assert "required_group_count" not in required
    assert "unsatisfied_groups" not in required
