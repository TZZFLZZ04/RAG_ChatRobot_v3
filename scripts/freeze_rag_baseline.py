from __future__ import annotations

import argparse
from datetime import datetime, timezone
import subprocess
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter, sleep
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from app.core.config import get_settings
from app.core.path_utils import evaluation_report_path

from app.rag.regression_gate import valid_number
from app.rag.run_identity import workspace_fingerprint
from app.workers.start import check_broker
from scripts.release_validation import (
    _config_snapshot, _validate_run, load_dataset, require, run_metadata, validate_stored,
)


SUMMARY_METRICS = {
    "product_retrieval_answer_p95_ms": "p95_answer_total_ms",
    "retrieval_p95_ms": "p95_retrieval_ms",
    "query_embedding_p95_ms": "p95_query_embedding_ms",
    "dense_search_p95_ms": "p95_dense_search_ms",
    "keyword_search_p95_ms": "p95_keyword_search_ms",
    "answer_generation_p95_ms": "p95_answer_generation_ms",
    "llm_judge_p95_ms": "p95_llm_judge_ms",
    "total_with_judge_p95_ms": "p95_total_ms",
}

# Quality metrics the release gate compares against, and where each lives in a report summary.
# Without these a frozen baseline records only latency, and §8.4's rule that quality must not
# drop by more than 0.02 has nothing to compare against — which was the state until now.
#
# Recorded with a sigma across the repeated runs for the same reason latency is: retrieval
# metrics are deterministic given a fixed index, but every answer metric depends on an LLM
# call, so one run is not a measurement (§2). The gate uses the fixed 0.02 bar from §8.4;
# a sigma much larger than that is itself the finding, and is what tells you the metric is too
# noisy to gate on rather than that the candidate regressed.
QUALITY_METRICS: dict[str, tuple[str, str]] = {
    "evidence_recall_at_k": ("evidence_metrics", "evidence_recall_at_k"),
    "evidence_precision_at_k": ("evidence_metrics", "evidence_precision_at_k"),
    "evidence_ndcg_at_k": ("evidence_metrics", "evidence_ndcg_at_k"),
    "retrieval_sufficiency": ("evidence_metrics", "retrieval_sufficiency"),
    "fact_completeness": ("answer_metrics", "fact_completeness"),
    "claim_correctness": ("answer_metrics", "claim_correctness"),
    "groundedness_score": ("answer_metrics", "groundedness_score"),
    "wrong_source_rate": ("source_metrics", "wrong_source_rate"),
    "abstention_accuracy": ("abstention_metrics", "abstention_accuracy"),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def summarize_metric(values: list[float | None]) -> dict[str, Any]:
    """Summarize one latency metric across runs.

    A metric absent from every run (judge latency on judge-off runs) is reported as unmeasured
    rather than raising, so it does not block freezing an otherwise complete baseline. A metric
    present in only some runs still raises: that is a real inconsistency between runs, not an
    intentionally absent measurement, and averaging across it would hide which runs contributed.
    """
    present = [value for value in values if value is not None]
    if not present:
        return {
            "measured_run_count": len(values), "run_count": len(values),
        "values_ms": [],
            "mean_ms": None,
            "sample_sigma_ms": None,
            "measured_run_count": 0,
            "run_count": len(values),
            "note": "not measured in any run (expected for judge latency on judge-off runs)",
        }
    if len(present) != len(values):
        raise ValueError(
            f"Metric measured in only {len(present)} of {len(values)} runs; the runs are not "
            "consistent, so a mean across them would hide which ones contributed."
        )
    if len(values) < 2:
        raise ValueError("At least two values are required to calculate sample sigma.")
    require(all(valid_number(value) for value in values), "Invalid latency.")
    metric_mean = mean(values)
    sample_sigma = stdev(values)
    two_sigma = 2 * sample_sigma
    two_sigma_percent = (two_sigma / metric_mean * 100) if metric_mean else 0.0
    threshold_percent = max(20.0, two_sigma_percent)
    return {
        "measured_run_count": len(values), "run_count": len(values),
        "values_ms": [round(value, 3) for value in values],
        "mean_ms": round(metric_mean, 3),
        "sample_sigma_ms": round(sample_sigma, 3),
        "two_sigma_ms": round(two_sigma, 3),
        "two_sigma_percent": round(two_sigma_percent, 3),
        "threshold_percent": round(threshold_percent, 3),
        "threshold_ms": round(metric_mean * threshold_percent / 100, 3),
        "threshold_basis": "2sigma" if two_sigma_percent > 20 else "20_percent",
    }


def calculate_quality_metrics(report: dict[str, Any]) -> dict[str, float | None]:
    """Pull the gated quality metrics out of a report summary.

    A metric the run did not produce yields None rather than 0.0. Zero would be a score, and
    scoring a metric nobody computed is the D1 mistake that made a source-only dataset report
    0.00 as though it had failed.
    """
    summary = report["summary"]
    values: dict[str, float | None] = {}
    for name, (section_name, field_name) in QUALITY_METRICS.items():
        section = summary.get(section_name) or {}
        value = section.get(field_name)
        values[name] = float(value) if isinstance(value, (int, float)) else None
    return values


def summarize_quality_metric(values: list[float | None]) -> dict[str, Any]:
    """Summarize one quality metric across runs, keeping "not measured" distinguishable.

    A metric absent from some runs but not others is reported with the count that carried it,
    so a mean over 2 of 3 runs cannot be mistaken for a mean over all of them.
    """
    present = [value for value in values if value is not None]
    if not present:
        return {
            "mean": None,
            "sample_sigma": None,
            "measured_run_count": 0,
            "run_count": len(values),
            "note": "not recorded in any run; the gate will report this metric unmeasurable",
        }
    entry: dict[str, Any] = {
        "mean": round(mean(present), 6),
        "sample_sigma": round(stdev(present), 6) if len(present) > 1 else None,
        "measured_run_count": len(present),
        "run_count": len(values),
        "values": [round(value, 6) for value in present],
    }
    if entry["sample_sigma"] is not None and entry["sample_sigma"] > 0.02:
        entry["note"] = (
            "sample sigma exceeds the 0.02 gate tolerance, so run-to-run noise alone can trip "
            "the gate; treat a single-run movement in this metric as inconclusive"
        )
    return entry


def calculate_run_metrics(report: dict[str, Any]) -> dict[str, float | None]:
    """Extract the latency figures a baseline records from one run.

    Judge latency is None on a judge-off run, and §7.3.2 requires runs to be judge-off. So a
    missing figure is carried as None rather than coerced: `float(None)` raised TypeError and
    made a judge-off baseline impossible to freeze, which contradicted the very rule that says
    the judge must not participate.

    A metric that stays None across runs is reported as unmeasured by summarize_metric, not as
    zero — a zero would read as "the judge took no time".
    """
    latency_summary = report["summary"]["latency_metrics"]
    metrics: dict[str, float | None] = {}
    for name, source_name in SUMMARY_METRICS.items():
        value = latency_summary.get(source_name)
        metrics[name] = float(value) if isinstance(value, (int, float)) else None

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


def build_baseline_artifact(
    *,
    reports: list[dict[str, Any]],
    run_metadata: list[dict[str, Any]],
    historical: bool = False,
) -> dict[str, Any]:
    if len(reports) < 3 or len(reports) != len(run_metadata):
        raise ValueError("A baseline requires matching metadata for at least three reports.")

    verified = [validate_stored(stored, historical=historical) for stored in reports]
    for field in ("report_id", "task_id", "report_sha256"):
        require(len({item[field] for item in verified}) == len(reports), f"Duplicate {field}.")
    for item, metadata in zip(verified, run_metadata, strict=True):
        require(all(item[key] == metadata.get(key) for key in item), "Metadata does not match report.")
        require(item["success"]["case_count"] == 31, "Refusal runs are evaluated separately.")
        for key in ("code_commit", "workspace_fingerprint", "dataset_version", "dataset_sha256", "config"):
            require(item[key] == verified[0][key], f"Run metadata differs for {key}.")
    validations = [item["success"] for item in verified]
    reports = [stored["report"] for stored in reports]
    per_run_metrics = [calculate_run_metrics(report) for report in reports]
    metric_names = list(per_run_metrics[0])
    metrics = {
        metric_name: summarize_metric(
            [run_metrics[metric_name] for run_metrics in per_run_metrics]
        )
        for metric_name in metric_names
    }
    per_run_quality = [calculate_quality_metrics(report) for report in reports]
    quality_metrics = {
        name: summarize_quality_metric([run[name] for run in per_run_quality])
        for name in QUALITY_METRICS
    }
    for key, entry in quality_metrics.items():
        require(entry["measured_run_count"] == len(reports) and
                all(valid_number(v) and v <= 1 for v in entry["values"]), f"Incomplete metric {key}.")
    extend = len(reports) < 5 and stdev(metrics["retrieval_p95_ms"]["values_ms"][:3]) < 100
    determinism = compare_deterministic_results(reports)

    return {
        "schema_version": 2,
        "judge_calibration": {
            "usable_for_gating": False,
            "agreement": 10 / 15,
            "source": "judge_calibration_deepseek_v2_complete_20260825.json",
        },
        "baseline_name": reports[0]["dataset_name"],
        "generated_at": _utc_now(),
        "run_count": len(reports),
        "traceability": {
            "dataset_version": verified[0]["dataset_version"],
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
                "wall_seconds": metadata.get("wall_seconds"),
                "report_sha256": metadata["report_sha256"],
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
        "quality_metrics": quality_metrics,
        "recommendation": {
            "extend_to_five_runs": extend,
            "reason": (
                "retrieval p95 sample sigma is below 100ms; use five runs to avoid "
                "underestimating known endpoint jitter."
                if extend
                else "The repeated-run count is sufficient for this baseline."
            ),
        },
        "measurement_notes": {
            "quality_gate": (
                "quality_metrics feeds scripts/check_release_gate.py, which blocks a release "
                "when a metric drops by more than 0.02 (proces.md §8.4). A metric absent from "
                "the baseline is reported unmeasurable and also blocks, rather than passing."
            ),
            "quality_sigma": (
                "Quality metrics carry a sample sigma because answer-side metrics depend on an "
                "LLM call and one run is not a measurement. A sigma above the 0.02 tolerance "
                "means run-to-run noise alone can trip the gate for that metric."
            ),
            "judge_not_required": (
                "A baseline may be frozen from judge-off runs: the judge failed calibration "
                "and gates nothing (§7.3.2), so requiring it would tie the baseline to a "
                "component barred from the decision it feeds."
            ),
            "sigma_definition": "Sample standard deviation of run-level P95 values.",
            "threshold_definition": "max(20%, 2 * sample_sigma / mean)",
            "product_latency": "p95_answer_total_ms includes retrieval, context build and generation.",
            "regression_tolerance": "2 sample standard deviations of the same P95",
        },
    }


def write_new(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)


def wait_for_task(task, timeout: float) -> dict:
    deadline = perf_counter() + timeout
    last_progress = None
    while not task.ready():
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for task_id={task.id}; check worker before resubmitting.")
        info = task.info
        if isinstance(info, dict):
            progress = (info.get("completed_cases"), info.get("total_cases"))
            if progress != last_progress:
                print(f"task_id={task.id} progress={progress[0]}/{progress[1]}", flush=True)
                last_progress = progress
        sleep(min(2, remaining))
    return task.get(propagate=True, timeout=timeout)


def run_once(args: argparse.Namespace) -> None:
    from app.workers.tasks import run_rag_evaluation_task

    settings = get_settings()
    require(settings.vector_backend == "milvus" and not settings.celery_task_ignore_result,
            "Release runs require Milvus and Celery results.")
    require(isfinite(args.timeout) and args.timeout > 0, "Expected a positive timeout.")
    output = Path(args.metadata_output)
    require(not output.exists(), "Choose a new metadata output for every task.")
    output.parent.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT)
    require(not dirty and head == args.code_commit, "Expected clean checkout at --code-commit.")
    data, digest = load_dataset(settings, args.dataset)
    expected = dict(code_commit=head, workspace_fingerprint=workspace_fingerprint(),
                    dataset_sha256=digest, dataset_version=data.dataset_version,
                    config=_config_snapshot(settings, dataset_path=args.dataset, collection_id=args.collection_id))
    payload = dict(dataset_path=args.dataset, collection_id=args.collection_id, answer_mode="generate",
                   llm_judge_mode=args.llm_judge_mode, persist=True)
    check_broker()
    started_at_iso = _utc_now()
    started_at = perf_counter()
    task = run_rag_evaluation_task.apply_async(
        args=[payload, "release-evaluation"],
        headers={"request_id": f"release-{args.run_label}", "release_expected": expected},
    )
    print(f"task_id={task.id}", flush=True)
    result = wait_for_task(task, args.timeout)
    stored = result["stored_report"]
    require(result["report_id"] == stored["report_id"], "Task returned a different report.")
    metadata = run_metadata(stored, str(task.id), settings, head, args.collection_id, args.dataset)
    require(all(metadata[k] == v for k, v in expected.items()), "Inputs changed during evaluation.")
    metadata.update(run_label=args.run_label, started_at=started_at_iso, completed_at=_utc_now(),
                    wall_seconds=round(perf_counter() - started_at, 3),
                    run_metrics=calculate_run_metrics(stored["report"]))
    write_new(output, metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


def _load_inputs(metadata_paths: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metadata = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in metadata_paths
    ]
    reports = []
    for item in metadata:
        report_path = evaluation_report_path(get_settings(), item["report_id"])
        reports.append(json.loads(report_path.read_text(encoding="utf-8")))
    return reports, metadata


class RetrievalMismatch(RuntimeError):
    """Strict retrieval equality failed after input validation."""


def analyze(args: argparse.Namespace, *, persist: bool) -> None:
    reports, metadata = _load_inputs(args.metadata)
    artifact = build_baseline_artifact(reports=reports, run_metadata=metadata, historical=not persist)
    diagnostics = getattr(args, "diagnostics", None)
    if diagnostics:
        from scripts.retrieval_diagnostics import diagnose

        index_path = getattr(args, "context_index", None)
        indices = json.loads(Path(index_path).read_text(encoding="utf-8")) if index_path else None
        summary = diagnose([item["report"] for item in reports], rrf_k=get_settings().rag_hybrid_rrf_k,
                           context_index=indices)
        summary["consistent"] = artifact["determinism"]["consistent"]
        write_new(Path(diagnostics), summary)
    if not artifact["determinism"]["consistent"]:
        raise RetrievalMismatch("Deterministic retrieval results differ; baseline cannot be frozen.")
    if persist and artifact["recommendation"]["extend_to_five_runs"]:
        raise RuntimeError("Retrieval p95 sigma is below 100ms; extend the baseline to five runs.")
    if persist:
        output_path = Path(args.output)
        write_new(output_path, artifact)
        print(f"baseline={output_path}", flush=True)
    if not diagnostics:
        print(json.dumps(artifact, ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and freeze a repeatable RAG latency baseline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check-broker", help="Check Redis before starting a release worker.")
    run_parser = subparsers.add_parser("run", help="Run one main or refusal evaluation through Celery.")
    run_parser.add_argument("--dataset", required=True)
    run_parser.add_argument("--collection-id", required=True)
    run_parser.add_argument("--code-commit", required=True)
    run_parser.add_argument("--run-label", required=True)
    run_parser.add_argument("--metadata-output", required=True)
    run_parser.add_argument(
        "--llm-judge-mode",
        choices=["off"], default="off", help="Release measurements exclude the diagnostic judge.",
    )
    run_parser.add_argument("--timeout", type=float, default=1800, help="Polling deadline in seconds.")

    for command in ("analyze", "freeze"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--metadata", action="append", required=True)
        if command == "analyze":
            command_parser.add_argument("--diagnostics", help="Write a new redacted pairwise JSON summary.")
            command_parser.add_argument("--context-index", help="Local content-bound chunk indices for diagnostics.")
        if command == "freeze":
            command_parser.add_argument("--output", required=True)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "check-broker":
        check_broker()
    elif args.command == "run":
        run_once(args)
    elif args.command == "analyze":
        if args.context_index and not args.diagnostics:
            raise SystemExit("--context-index requires --diagnostics")
        if not args.diagnostics:
            analyze(args, persist=False)
            return
        try:
            analyze(args, persist=False)
        except RetrievalMismatch as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from None
        except (ValueError, KeyError, TypeError, OSError, ArithmeticError, AttributeError) as exc:
            # Validation errors may contain the original reports or local paths.
            raise SystemExit(f"Diagnostic input or output invalid ({type(exc).__name__}).") from None
    else:
        analyze(args, persist=True)


if __name__ == "__main__":
    main()
