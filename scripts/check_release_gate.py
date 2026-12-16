"""Block a release when a candidate report regresses against a frozen baseline.

    python scripts/check_release_gate.py \
        --baseline data/evals/baselines/<name>.json \
        --candidate data/evals/reports/<report>.json

Exit codes are the interface: 0 to release, 1 to block. Anything other than a clean pass
blocks, including "incomparable" and "unmeasurable" — a gate that waves through metrics nobody
computed is not a gate.

The decision logic lives in app/rag/regression_gate.py and is unit-tested there; this file only
extracts the two metric sets from their respective file shapes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.regression_gate import (  # noqa: E402
    GateOutcome,
    check_comparability,
    valid_number,
    GateResult,
    evaluate_release_gate,
)


from scripts.freeze_rag_baseline import QUALITY_METRICS, summarize_metric, summarize_quality_metric
from scripts.release_validation import require, validate_stored


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_config(report: dict[str, Any]) -> dict[str, Any]:
    """Read the candidate's configuration from the report itself.

    Only keys the report actually records are returned. Filling a missing key with a default
    would invent agreement with the baseline and defeat the comparability check.
    """
    summary = report["summary"]
    config: dict[str, Any] = {}

    if summary.get("dataset_version") is not None:
        config["dataset_version"] = summary["dataset_version"]
    if summary.get("top_k") is not None:
        config["top_k"] = summary["top_k"]

    # The snapshot the run recorded about itself. Keys it omitted stay omitted.
    for key, value in (summary.get("run_config") or {}).items():
        if value is not None:
            config[key] = value

    return config


def candidate_metrics(report: dict[str, Any]) -> dict[str, float | None]:
    """Flatten the metrics the gate needs out of a report summary.

    Absent sections yield absent keys rather than zeros, so the gate sees "unmeasurable"
    instead of a fabricated score.
    """
    summary = report["summary"]
    evidence = summary.get("evidence_metrics") or {}
    answer = summary.get("answer_metrics") or {}
    source = summary.get("source_metrics") or {}
    abstention = summary.get("abstention_metrics") or {}
    latency = summary.get("latency_metrics") or {}

    metrics: dict[str, float | None] = {}
    for key, section, field in (
        ("evidence_recall_at_k", evidence, "evidence_recall_at_k"),
        ("retrieval_sufficiency", evidence, "retrieval_sufficiency"),
        ("evidence_ndcg_at_k", evidence, "evidence_ndcg_at_k"),
        ("fact_completeness", answer, "fact_completeness"),
        ("claim_correctness", answer, "claim_correctness"),
        ("groundedness_score", answer, "groundedness_score"),
        ("wrong_source_rate", source, "wrong_source_rate"),
        ("abstention_accuracy", abstention, "abstention_accuracy"),
        ("p95_answer_total_ms", latency, "p95_answer_total_ms"),
        ("p95_retrieval_ms", latency, "p95_retrieval_ms"),
    ):
        if field in section:
            metrics[key] = section[field]
    return metrics


def baseline_view(baseline: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float | None], dict[str, float]]:
    """Split a frozen baseline into config, gated metrics and per-metric sigmas."""
    traceability = baseline.get("traceability") or {}
    config = dict(traceability.get("config") or {})
    for key in ("dataset_version", "dataset_sha256"):
        config[key] = traceability.get(key)

    quality = dict(baseline.get("quality_metrics") or {})
    metrics: dict[str, float | None] = {
        name: entry.get("mean") if isinstance(entry, dict) else entry
        for name, entry in quality.items()
    }

    latency = baseline.get("metrics") or {}
    sigmas = {
        name: entry["sample_sigma_ms"]
        for name, entry in latency.items()
        if isinstance(entry, dict) and "sample_sigma_ms" in entry
    }
    for name, entry in quality.items():
        if isinstance(entry, dict) and "sample_sigma" in entry:
            sigmas[name] = entry["sample_sigma"]

    # The baseline's latency figures are stored under its own names; map the two the gate uses.
    for gate_name, baseline_name in (
        ("p95_answer_total_ms", "product_retrieval_answer_p95_ms"),
        ("p95_retrieval_ms", "retrieval_p95_ms"),
    ):
        entry = latency.get(baseline_name)
        if isinstance(entry, dict) and "mean_ms" in entry:
            metrics[gate_name] = entry["mean_ms"]

    return config, metrics, sigmas


def render(result: GateResult) -> None:
    icons = {
        GateOutcome.PASS: "ok  ",
        GateOutcome.REGRESSED: "FAIL",
        GateOutcome.UNMEASURABLE: "??  ",
        GateOutcome.INCOMPARABLE: "-   ",
    }
    print(f"outcome: {result.outcome.value.upper()}")
    print(f"summary: {result.summary}\n")

    if result.incomparable_keys:
        print("config keys that differ:")
        for item in result.incomparable_keys:
            print(f"  {item['key']}: baseline={item['baseline']!r} candidate={item['candidate']!r}")
        print(
            "\nNo metric deltas are shown: with these keys differing, a delta would describe a "
            "different measurement rather than a change in quality."
        )
        return

    print(f"{'metric':26} {'baseline':>12} {'candidate':>12} {'delta':>12} {'tol':>10}  verdict")
    print("-" * 92)
    for item in result.metrics:
        baseline = "-" if item.baseline is None else f"{item.baseline:.4f}"
        candidate = "-" if item.candidate is None else f"{item.candidate:.4f}"
        delta = "-" if item.delta is None else f"{item.delta:+.4f}"
        tolerance = "-" if item.tolerance is None else f"{item.tolerance:.4f}"
        print(
            f"{item.name:26} {baseline:>12} {candidate:>12} {delta:>12} {tolerance:>10}  "
            f"{icons[item.outcome]} {item.detail if item.outcome is not GateOutcome.PASS else ''}"
        )


def validate_candidate(baseline: dict, stored: dict) -> dict:
    require(baseline.get("schema_version") == 2, "Expected a current baseline.")
    candidate = validate_stored(stored)
    require(candidate["success"]["case_count"] == 31, "Expected main dataset.")
    trace = baseline["traceability"]
    require(trace["code_commit"] == candidate["code_commit"] and
            trace["workspace_fingerprint"] == candidate["workspace_fingerprint"],
            "Candidate and baseline must use the same release build.")
    validate_baseline(baseline)
    for key in ("report_id", "task_id", "report_sha256"):
        require(candidate[key] not in {r[key] for r in baseline["runs"]}, f"Reused {key}.")
    return candidate


def validate_baseline(baseline: dict) -> None:
    require(baseline.get("schema_version") == 2, "Expected a current baseline.")
    runs = baseline["runs"]
    n = len(runs)
    require(n >= 3 and baseline["run_count"] == n and baseline["determinism"]["consistent"] is True,
            "Insufficient or inconsistent runs.")
    for key in ("report_id", "task_id", "report_sha256"):
        ids = {run[key] for run in runs}
        require(len(ids) == n and all(ids), f"Missing or reused {key}.")
    for run in runs:
        success = run["success"]
        require(success["case_count"] == success["answer_count"] == success["abstention"]["scored_case_count"] == 31,
                "Incomplete baseline run.")
    for key in QUALITY_METRICS:
        entry = baseline["quality_metrics"][key]
        values = entry["values"]
        require(len(values) == n and all(valid_number(v) and v <= 1 for v in values) and
                entry == summarize_quality_metric(values), f"Invalid quality statistics for {key}.")
    for key in ("retrieval_p95_ms", "product_retrieval_answer_p95_ms"):
        entry = baseline["metrics"][key]
        values = [run["metrics"][key] for run in runs]
        require(entry == summarize_metric(values) and valid_number(entry["sample_sigma_ms"]),
                f"Invalid latency statistics for {key}.")
    if n < 5:
        from statistics import stdev
        require(stdev(baseline["metrics"]["retrieval_p95_ms"]["values_ms"][:3]) >= 100,
                "Five runs required by initial retrieval sigma.")


def compare(baseline: dict, candidate: dict) -> GateResult:
    report = candidate.get("report", candidate)
    config, metrics, sigmas = baseline_view(baseline)
    current = candidate_config(report)
    if not check_comparability(baseline_config=config, candidate_config=current):
        validate_candidate(baseline, candidate)
    return evaluate_release_gate(
        baseline_config=config, candidate_config=current, baseline_metrics=metrics,
        candidate_metrics=candidate_metrics(report), baseline_sigmas=sigmas,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--json", action="store_true", help="emit the verdict as JSON")
    args = parser.parse_args()

    try:
        result = compare(load_json(Path(args.baseline)), load_json(Path(args.candidate)))
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError, AttributeError) as exc:
        # Never log raw validation inputs (queries and retrieved passages).
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        result = GateResult(outcome=GateOutcome.UNMEASURABLE, summary=f"Invalid release evidence: {message}")

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        render(result)

    return 1 if result.blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
