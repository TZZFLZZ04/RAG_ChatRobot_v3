from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter, sleep
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SUMMARY_METRICS = {
    "retrieval_p95_ms": "p95_retrieval_ms",
    "query_embedding_p95_ms": "p95_query_embedding_ms",
    "dense_search_p95_ms": "p95_dense_search_ms",
    "keyword_search_p95_ms": "p95_keyword_search_ms",
    "answer_generation_p95_ms": "p95_answer_generation_ms",
    "llm_judge_p95_ms": "p95_llm_judge_ms",
    "total_with_judge_p95_ms": "p95_total_ms",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _nearest_rank_percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, ceil((percentile / 100) * len(ordered)) - 1))
    return float(ordered[index])


def summarize_metric(values: list[float]) -> dict[str, Any]:
    if len(values) < 2:
        raise ValueError("At least two values are required to calculate sample sigma.")
    metric_mean = mean(values)
    sample_sigma = stdev(values)
    two_sigma = 2 * sample_sigma
    two_sigma_percent = (two_sigma / metric_mean * 100) if metric_mean else 0.0
    threshold_percent = max(20.0, two_sigma_percent)
    return {
        "values_ms": [round(value, 3) for value in values],
        "mean_ms": round(metric_mean, 3),
        "sample_sigma_ms": round(sample_sigma, 3),
        "two_sigma_ms": round(two_sigma, 3),
        "two_sigma_percent": round(two_sigma_percent, 3),
        "threshold_percent": round(threshold_percent, 3),
        "threshold_ms": round(metric_mean * threshold_percent / 100, 3),
        "threshold_basis": "2sigma" if two_sigma_percent > 20 else "20_percent",
    }


def calculate_run_metrics(report: dict[str, Any]) -> dict[str, float]:
    latency_summary = report["summary"]["latency_metrics"]
    metrics = {
        name: float(latency_summary[source_name])
        for name, source_name in SUMMARY_METRICS.items()
    }
    product_values = [
        float(case["latency_metrics"]["retrieval_ms"])
        + float(case["latency_metrics"]["answer_generation_ms"])
        for case in report["case_results"]
    ]
    metrics["product_retrieval_answer_p95_ms"] = _nearest_rank_percentile(
        product_values,
        95,
    )
    return metrics


def compare_deterministic_results(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not reports:
        raise ValueError("At least one report is required.")
    baseline = reports[0]
    differences: list[dict[str, Any]] = []

    for run_index, report in enumerate(reports[1:], start=2):
        for field_name in ("primary_label_level", "source_metrics"):
            if report["summary"].get(field_name) != baseline["summary"].get(field_name):
                differences.append(
                    {
                        "run": run_index,
                        "case_id": None,
                        "field": f"summary.{field_name}",
                    }
                )

        baseline_cases = baseline["case_results"]
        current_cases = report["case_results"]
        if [case["case_id"] for case in current_cases] != [
            case["case_id"] for case in baseline_cases
        ]:
            differences.append({"run": run_index, "case_id": None, "field": "case_order"})
            continue

        for baseline_case, current_case in zip(baseline_cases, current_cases, strict=True):
            case_id = baseline_case["case_id"]
            for field_name in ("primary_label_level", "source_metrics"):
                if current_case.get(field_name) != baseline_case.get(field_name):
                    differences.append(
                        {"run": run_index, "case_id": case_id, "field": field_name}
                    )
            baseline_retrieved = [
                (item["chunk_id"], item["score"])
                for item in baseline_case["retrieved"]
            ]
            current_retrieved = [
                (item["chunk_id"], item["score"])
                for item in current_case["retrieved"]
            ]
            if current_retrieved != baseline_retrieved:
                differences.append(
                    {
                        "run": run_index,
                        "case_id": case_id,
                        "field": "retrieved",
                        "baseline": baseline_retrieved,
                        "current": current_retrieved,
                    }
                )

    return {
        "consistent": not differences,
        "difference_count": len(differences),
        "differences": differences,
    }


def _validate_run(report: dict[str, Any]) -> dict[str, int]:
    cases = report["case_results"]
    answer_count = sum(bool(case.get("answer")) for case in cases)
    judge_count = sum(bool(case.get("llm_judge_metrics")) for case in cases)
    if answer_count != len(cases) or judge_count != len(cases):
        raise ValueError(
            f"Incomplete run: answers={answer_count}/{len(cases)}, "
            f"judges={judge_count}/{len(cases)}."
        )
    return {
        "case_count": len(cases),
        "answer_count": answer_count,
        "judge_count": judge_count,
    }


def build_baseline_artifact(
    *,
    reports: list[dict[str, Any]],
    run_metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(reports) < 3 or len(reports) != len(run_metadata):
        raise ValueError("A baseline requires matching metadata for at least three reports.")

    validations = [_validate_run(report) for report in reports]
    traceability_fields = (
        "code_commit",
        "workspace_fingerprint",
        "config",
        "dataset_sha256",
    )
    for field_name in traceability_fields:
        values = {json.dumps(item[field_name], sort_keys=True) for item in run_metadata}
        if len(values) != 1:
            raise ValueError(f"Run metadata differs for traceability field: {field_name}")

    per_run_metrics = [calculate_run_metrics(report) for report in reports]
    metric_names = list(per_run_metrics[0])
    metrics = {
        metric_name: summarize_metric(
            [run_metrics[metric_name] for run_metrics in per_run_metrics]
        )
        for metric_name in metric_names
    }
    retrieval_sigma = metrics["retrieval_p95_ms"]["sample_sigma_ms"]
    determinism = compare_deterministic_results(reports)

    return {
        "schema_version": 1,
        "baseline_name": "deepseek-academic-prompts-milvus-stage2",
        "generated_at": _utc_now(),
        "run_count": len(reports),
        "traceability": {
            "code_commit": run_metadata[0]["code_commit"],
            "workspace_fingerprint": run_metadata[0]["workspace_fingerprint"],
            "dataset_sha256": run_metadata[0]["dataset_sha256"],
            "config": run_metadata[0]["config"],
            "cross_backend_comparison_allowed": False,
        },
        "runs": [
            {
                "report_id": metadata["report_id"],
                "task_id": metadata.get("task_id"),
                "started_at": metadata.get("started_at"),
                "completed_at": metadata.get("completed_at"),
                "wall_seconds": metadata["wall_seconds"],
                "success": validation,
                "metrics": run_metrics,
            }
            for metadata, validation, run_metrics in zip(
                run_metadata,
                validations,
                per_run_metrics,
                strict=True,
            )
        ],
        "determinism": determinism,
        "metrics": metrics,
        "recommendation": {
            "extend_to_five_runs": len(reports) == 3 and retrieval_sigma < 100,
            "reason": (
                "retrieval p95 sample sigma is below 100ms; use five runs to avoid "
                "underestimating known endpoint jitter."
                if len(reports) == 3 and retrieval_sigma < 100
                else "The repeated-run count is sufficient for this baseline."
            ),
        },
        "measurement_notes": {
            "sigma_definition": "Sample standard deviation of run-level P95 values.",
            "threshold_definition": "max(20%, 2 * sample_sigma / mean)",
            "product_latency": (
                "product_retrieval_answer_p95_ms is calculated per case from "
                "retrieval_ms + answer_generation_ms; offline Judge is excluded."
            ),
            "total_latency": "total_with_judge_p95_ms includes offline Judge cost.",
        },
        "stage4_findings": {
            "query_embedding_is_primary_bottleneck": (
                "Stage 1B measured query embedding at 2044.7ms, 66.3% of retrieval; "
                "prioritize endpoint/model/batching/cache improvements over retrieval orchestration."
            ),
            "parallelization_candidate": (
                "keyword_search does not depend on query embedding; revise §8.3 C item 8 "
                "to keyword_search in parallel with query_embedding."
            ),
            "rerank_budget": (
                "RRF fusion plus rerank consumed less than 0.1% of retrieval, leaving "
                "latency budget for a future cross-encoder reranker."
            ),
        },
    }


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _workspace_fingerprint() -> str:
    paths = [
        *sorted((PROJECT_ROOT / "app").rglob("*.py")),
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "Dockerfile",
        PROJECT_ROOT / "docker-compose.yml",
        PROJECT_ROOT / "scripts" / "freeze_rag_baseline.py",
    ]
    digest = sha256()
    for path in paths:
        relative_path = path.relative_to(PROJECT_ROOT).as_posix()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _config_snapshot(settings, *, dataset_path: str) -> dict[str, Any]:
    return {
        "answer_model": settings.openai_model,
        "judge_model": settings.rag_eval_llm_judge_model or settings.openai_model,
        "embedding_model": settings.openai_embedding_model,
        "base_url": str(settings.openai_base_url),
        "vector_backend": settings.vector_backend,
        "milvus_collection": settings.milvus_collection,
        "chunk_size": settings.rag_chunk_size,
        "chunk_overlap": settings.rag_chunk_overlap,
        "top_k": settings.rag_top_k,
        "hybrid_search": settings.rag_use_hybrid_search,
        "rerank": settings.rag_use_rerank,
        "dataset_path": dataset_path,
        "answer_mode": "generate",
        "judge_mode": "auto",
    }


def run_once(args: argparse.Namespace) -> None:
    from app.core.config import get_settings
    from app.workers.celery_app import celery_app
    from app.workers.tasks import run_rag_evaluation_task

    settings = get_settings()
    if settings.vector_backend.lower() != "milvus":
        raise RuntimeError("Stage 2 baseline must run with VECTOR_BACKEND=milvus.")

    dataset_file = settings.eval_data_dir / args.dataset
    payload = {
        "dataset_path": args.dataset,
        "collection_id": args.collection_id,
        "answer_mode": "generate",
        "llm_judge_mode": "auto",
        "persist": True,
    }
    started_at_iso = _utc_now()
    started_at = perf_counter()
    task = run_rag_evaluation_task.apply_async(
        args=[payload, "stage2-baseline"],
        headers={"request_id": f"stage2-{args.run_label}"},
    )
    print(f"task_id={task.id}", flush=True)

    last_progress = None
    while not task.ready():
        current = celery_app.AsyncResult(task.id)
        metadata = current.info if isinstance(current.info, dict) else {}
        progress = (
            str(current.state),
            int(metadata.get("completed_cases", 0)),
            int(metadata.get("total_cases", 31)),
        )
        if progress != last_progress:
            print(f"progress={progress[0]} {progress[1]}/{progress[2]}", flush=True)
            last_progress = progress
        sleep(2)

    result = task.get(propagate=True)
    stored_report = result["stored_report"]
    report = stored_report["report"]
    validation = _validate_run(report)
    if validation["case_count"] != 31:
        raise RuntimeError(f"Expected 31 cases, got {validation['case_count']}.")

    metadata = {
        "run_label": args.run_label,
        "task_id": str(task.id),
        "report_id": stored_report["report_id"],
        "started_at": started_at_iso,
        "completed_at": _utc_now(),
        "wall_seconds": round(perf_counter() - started_at, 3),
        "code_commit": args.code_commit,
        "workspace_fingerprint": _workspace_fingerprint(),
        "dataset_sha256": _sha256_file(dataset_file),
        "config": _config_snapshot(settings, dataset_path=args.dataset),
        "success": validation,
        "run_metrics": calculate_run_metrics(report),
    }
    output_path = Path(args.metadata_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


def _load_inputs(metadata_paths: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metadata = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in metadata_paths
    ]
    reports = []
    for item in metadata:
        report_path = (
            PROJECT_ROOT / "data" / "evals" / "reports" / f"{item['report_id']}.json"
        )
        reports.append(json.loads(report_path.read_text(encoding="utf-8"))["report"])
    return reports, metadata


def analyze(args: argparse.Namespace, *, persist: bool) -> None:
    reports, metadata = _load_inputs(args.metadata)
    artifact = build_baseline_artifact(reports=reports, run_metadata=metadata)
    if not artifact["determinism"]["consistent"]:
        raise RuntimeError("Deterministic retrieval results differ; baseline cannot be frozen.")
    if persist and artifact["recommendation"]["extend_to_five_runs"]:
        raise RuntimeError("Retrieval p95 sigma is below 100ms; extend the baseline to five runs.")
    if persist:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"baseline={output_path}", flush=True)
    print(json.dumps(artifact, ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and freeze a repeatable RAG latency baseline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run one 31-case evaluation through Celery.")
    run_parser.add_argument("--dataset", required=True)
    run_parser.add_argument("--collection-id", required=True)
    run_parser.add_argument("--code-commit", required=True)
    run_parser.add_argument("--run-label", required=True)
    run_parser.add_argument("--metadata-output", required=True)

    for command in ("analyze", "freeze"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--metadata", action="append", required=True)
        if command == "freeze":
            command_parser.add_argument("--output", required=True)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        run_once(args)
    elif args.command == "analyze":
        analyze(args, persist=False)
    else:
        analyze(args, persist=True)


if __name__ == "__main__":
    main()
