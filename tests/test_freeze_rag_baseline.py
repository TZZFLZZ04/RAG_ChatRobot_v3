from __future__ import annotations

from copy import deepcopy

from scripts.freeze_rag_baseline import (
    build_baseline_artifact,
    calculate_run_metrics,
    compare_deterministic_results,
    summarize_metric,
)


def _report(*, score: float = 0.9, chunk_id: str = "chunk-1") -> dict:
    return {
        "summary": {
            "total_cases": 2,
            "primary_label_level": "source-only",
            "source_metrics": {
                "case_count": 2,
                "source_match": 1.0,
                "source_hit_rate": 1.0,
            },
            "latency_metrics": {
                "p95_retrieval_ms": 100.0,
                "p95_query_embedding_ms": 50.0,
                "p95_dense_search_ms": 30.0,
                "p95_keyword_search_ms": 20.0,
                "p95_answer_generation_ms": 200.0,
                "p95_llm_judge_ms": 300.0,
                "p95_total_ms": 600.0,
            },
        },
        "case_results": [
            {
                "case_id": "case-1",
                "primary_label_level": "source-only",
                "source_metrics": {"source_match": 1.0, "source_hit_rate": 1.0},
                "answer": "answer-1",
                "llm_judge_metrics": {"overall_score": 0.8},
                "retrieved": [{"chunk_id": chunk_id, "score": score}],
                "latency_metrics": {
                    "retrieval_ms": 100.0,
                    "answer_generation_ms": 200.0,
                    "llm_judge_ms": 300.0,
                    "total_ms": 600.0,
                },
            },
            {
                "case_id": "case-2",
                "primary_label_level": "source-only",
                "source_metrics": {"source_match": 1.0, "source_hit_rate": 1.0},
                "answer": "answer-2",
                "llm_judge_metrics": {"overall_score": 0.9},
                "retrieved": [{"chunk_id": "chunk-2", "score": 0.8}],
                "latency_metrics": {
                    "retrieval_ms": 150.0,
                    "answer_generation_ms": 250.0,
                    "llm_judge_ms": 350.0,
                    "total_ms": 750.0,
                },
            },
        ],
    }


def test_summarize_metric_uses_sample_sigma_and_larger_threshold() -> None:
    summary = summarize_metric([100.0, 110.0, 130.0])

    assert summary["mean_ms"] == 113.333
    assert summary["sample_sigma_ms"] == 15.275
    assert summary["two_sigma_ms"] == 30.551
    assert summary["threshold_percent"] == 26.956
    assert summary["threshold_basis"] == "2sigma"


def test_calculate_run_metrics_computes_product_p95_per_case() -> None:
    metrics = calculate_run_metrics(_report())

    assert metrics["retrieval_p95_ms"] == 100.0
    assert metrics["product_retrieval_answer_p95_ms"] == 400.0
    assert metrics["total_with_judge_p95_ms"] == 600.0


def test_deterministic_comparison_requires_exact_chunk_order_and_score() -> None:
    report = _report()
    matching = deepcopy(report)
    changed = _report(score=0.900001)

    assert compare_deterministic_results([report, matching])["consistent"] is True
    comparison = compare_deterministic_results([report, changed])
    assert comparison["consistent"] is False
    assert comparison["differences"][0]["field"] == "retrieved"


def test_build_baseline_artifact_requires_successful_runs_and_matching_snapshots() -> None:
    reports = [_report(), _report(), _report()]
    metadata = [
        {
            "report_id": f"report-{index}",
            "wall_seconds": 1.0,
            "code_commit": "abc123",
            "workspace_fingerprint": "fingerprint",
            "config": {"vector_backend": "milvus"},
            "dataset_sha256": "dataset-sha",
        }
        for index in range(3)
    ]

    artifact = build_baseline_artifact(reports=reports, run_metadata=metadata)

    assert artifact["run_count"] == 3
    assert artifact["determinism"]["consistent"] is True
    assert artifact["traceability"]["code_commit"] == "abc123"
    assert artifact["metrics"]["retrieval_p95_ms"]["sample_sigma_ms"] == 0.0
    assert artifact["recommendation"]["extend_to_five_runs"] is True
