"""End-to-end tests for the release gate CLI and the quality figures it reads.

The gate's decision logic is unit-tested in test_regression_gate.py. What is checked here is
the plumbing that decides *what* gets compared: extracting metrics from a report, reading a
frozen baseline, and the exit code that a CI job would act on.

The extraction is where a gate quietly stops working: a metric read from the wrong key comes
back None, the gate reports "unmeasurable", and someone adds a default to make it green.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.check_release_gate import (
    baseline_view,
    candidate_config,
    candidate_metrics,
)
from scripts.freeze_rag_baseline import (
    QUALITY_METRICS,
    calculate_quality_metrics,
    summarize_quality_metric,
    _validate_run,
)

REPORT = {
    "summary": {
        "dataset_name": "d",
        "dataset_version": "2026-08-25-evidence-v3",
        "total_cases": 31,
        "top_k": 20,
        "run_config": {
            "vector_backend": "milvus",
            "embedding_model": "nemotron",
            "chunk_size": 500,
            "chunk_overlap": 80,
            "hybrid_search": True,
            "rerank": True,
            "application_collection_id": "c89481cd",
            "milvus_collection": "chatrobot_documents_nemotron_2048",
        },
        "evidence_metrics": {
            "evidence_recall_at_k": 0.9624,
            "evidence_precision_at_k": 0.5,
            "evidence_ndcg_at_k": 0.9,
            "retrieval_sufficiency": 0.9677,
        },
        "answer_metrics": {
            "fact_completeness": 0.9871,
            "claim_correctness": 1.0,
            "groundedness_score": 0.5155,
        },
        "source_metrics": {"wrong_source_rate": 0.1726},
        "abstention_metrics": {"abstention_accuracy": 1.0},
        "latency_metrics": {"p95_answer_total_ms": 9942.0, "p95_retrieval_ms": 6486.0},
    },
    "case_results": [],
}


def test_candidate_metrics_extracts_every_gated_metric() -> None:
    """Guards the quiet failure: a wrong key yields None and the gate reads "unmeasurable"."""
    metrics = candidate_metrics(REPORT)

    for name in (
        "evidence_recall_at_k",
        "retrieval_sufficiency",
        "evidence_ndcg_at_k",
        "fact_completeness",
        "claim_correctness",
        "groundedness_score",
        "wrong_source_rate",
        "abstention_accuracy",
        "p95_answer_total_ms",
        "p95_retrieval_ms",
    ):
        assert name in metrics, name
        assert metrics[name] is not None, name


def test_every_extracted_field_exists_on_the_real_summary_schema() -> None:
    """Checks the keys against the schema, not against a hand-written fixture.

    This is the test that was needed. The first version of this file asserted extraction
    against a fixture the author wrote, which used `abstention_metrics.accuracy` — the field is
    actually `abstention_accuracy`. The fixture encoded the same mistake as the code, so the
    test passed while the real metric silently read None and the gate called it unmeasurable
    with a value of 1.0 sitting in the report.

    A fixture can only confirm the author's assumption. The schema is the authority.
    """
    from app.schemas.rag_eval import (
        RagAbstentionMetricSummary,
        RagAnswerMetricSummary,
        RagEvidenceMetricSummary,
        RagLatencyMetricSummary,
        RagSourceMetricSummary,
    )

    schema_by_section = {
        "evidence_metrics": RagEvidenceMetricSummary,
        "answer_metrics": RagAnswerMetricSummary,
        "source_metrics": RagSourceMetricSummary,
        "abstention_metrics": RagAbstentionMetricSummary,
        "latency_metrics": RagLatencyMetricSummary,
    }

    # (section, field) pairs the extractor reads, mirrored from check_release_gate.py.
    read_pairs = [
        ("evidence_metrics", "evidence_recall_at_k"),
        ("evidence_metrics", "retrieval_sufficiency"),
        ("evidence_metrics", "evidence_ndcg_at_k"),
        ("answer_metrics", "fact_completeness"),
        ("answer_metrics", "claim_correctness"),
        ("answer_metrics", "groundedness_score"),
        ("source_metrics", "wrong_source_rate"),
        ("abstention_metrics", "abstention_accuracy"),
        ("latency_metrics", "p95_answer_total_ms"),
        ("latency_metrics", "p95_retrieval_ms"),
    ]

    missing = [
        f"{section}.{field}"
        for section, field in read_pairs
        if field not in schema_by_section[section].model_fields
    ]

    assert missing == []


def test_the_freeze_scripts_quality_keys_exist_on_the_schema() -> None:
    """Same authority check for the baseline side, which had the identical wrong key."""
    from app.schemas.rag_eval import (
        RagAbstentionMetricSummary,
        RagAnswerMetricSummary,
        RagEvidenceMetricSummary,
        RagSourceMetricSummary,
    )

    schema_by_section = {
        "evidence_metrics": RagEvidenceMetricSummary,
        "answer_metrics": RagAnswerMetricSummary,
        "source_metrics": RagSourceMetricSummary,
        "abstention_metrics": RagAbstentionMetricSummary,
    }

    missing = [
        f"{section}.{field}"
        for section, field in QUALITY_METRICS.values()
        if field not in schema_by_section[section].model_fields
    ]

    assert missing == []


def test_the_fixture_agrees_with_the_schema() -> None:
    """Keeps the fixture honest, so it cannot drift back into encoding a wrong key."""
    from app.schemas.rag_eval import RagAbstentionMetricSummary

    assert "abstention_accuracy" in REPORT["summary"]["abstention_metrics"]
    assert "abstention_accuracy" in RagAbstentionMetricSummary.model_fields


def test_an_absent_section_yields_an_absent_metric_not_zero() -> None:
    report = json.loads(json.dumps(REPORT))
    del report["summary"]["answer_metrics"]

    metrics = candidate_metrics(report)

    assert "fact_completeness" not in metrics


def test_candidate_config_reads_the_run_snapshot() -> None:
    config = candidate_config(REPORT)

    assert config["vector_backend"] == "milvus"
    assert config["top_k"] == 20
    assert config["dataset_version"] == "2026-08-25-evidence-v3"
    assert config["chunk_size"] == 500


def test_a_null_snapshot_field_stays_absent_rather_than_becoming_none() -> None:
    """A recorded None must not enter the config as a value.

    Otherwise it would compare unequal to a baseline that simply never had the key, and every
    comparison would be incomparable for a reason that is not a real difference.
    """
    report = json.loads(json.dumps(REPORT))
    report["summary"]["run_config"]["vector_backend"] = None

    config = candidate_config(report)

    assert "vector_backend" not in config


def test_quality_metrics_are_extracted_from_a_report_for_the_baseline() -> None:
    values = calculate_quality_metrics(REPORT)

    assert set(values) == set(QUALITY_METRICS)
    assert values["evidence_recall_at_k"] == pytest.approx(0.9624)


def test_a_missing_quality_metric_is_none_not_zero() -> None:
    report = json.loads(json.dumps(REPORT))
    del report["summary"]["source_metrics"]

    values = calculate_quality_metrics(report)

    assert values["wrong_source_rate"] is None


def test_quality_summary_reports_how_many_runs_actually_measured_it() -> None:
    """A mean over 2 of 3 runs must not read as a mean over all 3."""
    entry = summarize_quality_metric([0.9, None, 0.92])

    assert entry["measured_run_count"] == 2
    assert entry["run_count"] == 3


def test_quality_summary_flags_a_metric_too_noisy_to_gate() -> None:
    """A sigma above the 0.02 tolerance means noise alone can trip the gate."""
    entry = summarize_quality_metric([0.5, 0.9, 0.7])

    assert entry["sample_sigma"] > 0.02
    assert "sigma" in entry.get("note", "").lower()


def test_a_metric_measured_in_no_run_is_reported_as_such() -> None:
    entry = summarize_quality_metric([None, None, None])

    assert entry["mean"] is None
    assert entry["measured_run_count"] == 0


def test_freezing_a_baseline_does_not_require_the_judge() -> None:
    """§7.3.2: the judge gates nothing, so a baseline must be freezable without it.

    Before this, _validate_run demanded judge coverage on every case, which tied every
    baseline to a component barred from the decision it feeds.
    """
    report = {
        "case_results": [
            {"case_id": "a", "answer": "x", "llm_judge_metrics": None},
            {"case_id": "b", "answer": "y", "llm_judge_metrics": None},
        ]
    }

    validation = _validate_run(report)

    assert validation["answer_count"] == 2
    assert validation["judge_count"] == 0


def test_judge_latency_absent_does_not_break_metric_extraction() -> None:
    """§7.3.2 requires judge-off runs, so a baseline must be freezable from one.

    `float(None)` raised TypeError here, which made a judge-off baseline impossible to freeze —
    the script contradicted the very rule saying the judge must not participate. Relaxing
    _validate_run alone was not enough; the payload and the metric extraction both had to change.
    """
    from scripts.freeze_rag_baseline import calculate_run_metrics

    report = {
        "summary": {
            "latency_metrics": {
                "p95_retrieval_ms": 100.0,
                "p95_query_embedding_ms": 50.0,
                "p95_dense_search_ms": 10.0,
                "p95_keyword_search_ms": 5.0,
                "p95_answer_generation_ms": 200.0,
                "p95_llm_judge_ms": None,
                "p95_total_ms": 310.0,
            }
        },
        "case_results": [
            {"latency_metrics": {"retrieval_ms": 100.0, "answer_generation_ms": 200.0}}
        ],
    }

    metrics = calculate_run_metrics(report)

    assert metrics["llm_judge_p95_ms"] is None
    assert metrics["product_retrieval_answer_p95_ms"] == 300.0


def test_a_metric_missing_from_every_run_is_reported_not_raised() -> None:
    from scripts.freeze_rag_baseline import summarize_metric

    entry = summarize_metric([None, None, None])

    assert entry["mean_ms"] is None
    assert entry["measured_run_count"] == 0


def test_a_metric_missing_from_only_some_runs_raises() -> None:
    """Partial coverage is an inconsistency between runs, not an intentional absence.

    Averaging across it would hide which runs contributed, which is the same failure as a mean
    over 2 of 3 quality runs reading as a mean over all 3.
    """
    from scripts.freeze_rag_baseline import summarize_metric

    with pytest.raises(ValueError, match="only 2 of 3"):
        summarize_metric([100.0, None, 105.0])


def test_the_run_subcommand_defaults_to_judge_off() -> None:
    """The default is the §7.3.2-compliant one, so the compliant path needs no extra flag.

    It also matters for cost: running the judge on 31 cases roughly triples the API calls of a
    baseline run, for numbers that gate nothing.
    """
    from scripts.freeze_rag_baseline import build_parser

    args = build_parser().parse_args(
        [
            "run",
            "--dataset",
            "d.json",
            "--collection-id",
            "c",
            "--code-commit",
            "abc",
            "--run-label",
            "run1",
            "--metadata-output",
            "tmp/run1.json",
        ]
    )

    assert args.llm_judge_mode == "off"


def test_a_judge_off_baseline_can_be_frozen_end_to_end() -> None:
    """The property that matters, asserted on the whole artifact rather than one function."""
    from scripts.freeze_rag_baseline import build_baseline_artifact

    def make_report(offset: float) -> dict:
        cases = [
            {
                "case_id": f"c{index}",
                "answer": "a",
                "llm_judge_metrics": None,
                "primary_label_level": "evidence",
                "source_metrics": {"source_match": 1.0},
                "retrieved": [{"chunk_id": f"k{index}", "score": 0.9}],
                "latency_metrics": {
                    "retrieval_ms": 100.0 + offset,
                    "answer_generation_ms": 200.0,
                },
            }
            for index in range(31)
        ]
        return {
            "summary": {
                "latency_metrics": {
                    "p95_retrieval_ms": 100.0 + offset,
                    "p95_query_embedding_ms": 50.0,
                    "p95_dense_search_ms": 10.0,
                    "p95_keyword_search_ms": 5.0,
                    "p95_answer_generation_ms": 200.0,
                    "p95_llm_judge_ms": None,
                    "p95_total_ms": 310.0 + offset,
                },
                "evidence_metrics": {
                    "evidence_recall_at_k": 0.96,
                    "evidence_precision_at_k": 0.5,
                    "evidence_ndcg_at_k": 0.9,
                    "retrieval_sufficiency": 0.967,
                },
                "answer_metrics": {
                    "fact_completeness": 0.98,
                    "claim_correctness": 1.0,
                    "groundedness_score": 0.51,
                },
                "source_metrics": {"wrong_source_rate": 0.17},
                "abstention_metrics": {"abstention_accuracy": 1.0},
            },
            "case_results": cases,
        }

    config = {"top_k": 20, "vector_backend": "milvus"}
    metadata = [
        {
            "code_commit": "abc",
            "workspace_fingerprint": "fp",
            "dataset_sha256": "ds",
            "config": config,
            "report_id": f"r{index}",
            "wall_seconds": 1.0,
        }
        for index in range(3)
    ]

    artifact = build_baseline_artifact(
        reports=[make_report(0), make_report(2), make_report(4)],
        run_metadata=metadata,
    )

    assert artifact["metrics"]["llm_judge_p95_ms"]["mean_ms"] is None
    assert artifact["metrics"]["retrieval_p95_ms"]["sample_sigma_ms"] == 2.0
    assert artifact["quality_metrics"]["evidence_recall_at_k"]["mean"] == 0.96
    assert artifact["runs"][0]["success"]["judge_count"] == 0


def test_an_incomplete_answer_run_is_still_rejected() -> None:
    """§8.4 requires 31/31; a baseline from a partial run sets the bar from survivors."""
    report = {
        "case_results": [
            {"case_id": "a", "answer": "x"},
            {"case_id": "b", "answer": None},
        ]
    }

    with pytest.raises(ValueError, match="Incomplete run"):
        _validate_run(report)


def test_baseline_view_reads_quality_means_and_sigmas() -> None:
    baseline = {
        "traceability": {"config": {"top_k": 20, "vector_backend": "milvus"}},
        "quality_metrics": {
            "evidence_recall_at_k": {"mean": 0.96, "sample_sigma": 0.001},
        },
        "metrics": {
            "retrieval_p95_ms": {"mean_ms": 6486.0, "sample_sigma_ms": 400.0},
            "product_retrieval_answer_p95_ms": {"mean_ms": 9942.0, "sample_sigma_ms": 500.0},
        },
    }

    config, metrics, sigmas = baseline_view(baseline)

    assert config["top_k"] == 20
    assert metrics["evidence_recall_at_k"] == 0.96
    assert metrics["p95_retrieval_ms"] == 6486.0
    assert sigmas["retrieval_p95_ms"] == 400.0
    assert sigmas["evidence_recall_at_k"] == 0.001


def test_the_cli_exits_nonzero_when_it_refuses_to_compare(tmp_path: Path) -> None:
    """The exit code is the interface a CI job acts on, so it is asserted end to end."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "traceability": {"config": {"top_k": 5, "vector_backend": "milvus"}},
                "quality_metrics": {"evidence_recall_at_k": {"mean": 0.96}},
                "metrics": {},
            }
        ),
        encoding="utf-8",
    )
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(REPORT), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/check_release_gate.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert result.returncode == 1
    assert "INCOMPARABLE" in result.stdout
    # top_k differs (5 vs 20), which is exactly the kind of difference that must not be
    # rendered as a quality delta.
    assert "top_k" in result.stdout


def test_the_cli_exits_zero_on_a_clean_pass(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "traceability": {
                    "config": {
                        "top_k": 20,
                        "vector_backend": "milvus",
                        "embedding_model": "nemotron",
                        "chunk_size": 500,
                        "chunk_overlap": 80,
                        "hybrid_search": True,
                        "rerank": True,
                        "application_collection_id": "c89481cd",
                        "milvus_collection": "chatrobot_documents_nemotron_2048",
                    },
                    "dataset_version": "2026-08-25-evidence-v3",
                },
                "quality_metrics": {
                    name: {"mean": value}
                    for name, value in {
                        "evidence_recall_at_k": 0.9624,
                        "retrieval_sufficiency": 0.9677,
                        "evidence_ndcg_at_k": 0.9,
                        "fact_completeness": 0.9871,
                        "claim_correctness": 1.0,
                        "groundedness_score": 0.5155,
                        "wrong_source_rate": 0.1726,
                        "abstention_accuracy": 1.0,
                    }.items()
                },
                "metrics": {
                    "retrieval_p95_ms": {"mean_ms": 6486.0, "sample_sigma_ms": 400.0},
                    "product_retrieval_answer_p95_ms": {
                        "mean_ms": 9942.0,
                        "sample_sigma_ms": 500.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(REPORT), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/check_release_gate.py",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout
