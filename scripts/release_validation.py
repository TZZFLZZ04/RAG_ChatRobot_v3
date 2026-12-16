"""Validate local release evidence against the actual dataset and worker output."""
from __future__ import annotations

from hashlib import sha256
import re
from typing import Any

from app.core.config import Settings, get_settings
from app.core.path_utils import evaluation_path
from app.rag.abstention import score_abstention
from app.rag.regression_gate import COMPARABILITY_KEYS, check_comparability, valid_number
from app.rag.run_identity import release_config as _config_snapshot, report_digest, workspace_fingerprint
from app.schemas.rag_eval import RagEvaluationDataset, RagEvaluationStoredReport
from app.services.rag_evaluation_service import RagEvaluationService


def require(condition: object, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def load_dataset(settings: Settings, relative: str) -> tuple[RagEvaluationDataset, str]:
    path = evaluation_path(settings.eval_data_dir, relative)
    require(path.suffix == ".json" and not path.is_relative_to(settings.eval_report_dir.resolve()),
            "Expected a versioned JSON dataset outside the report directory.")
    raw = path.read_bytes()
    data = RagEvaluationDataset.model_validate_json(raw)
    require(data.dataset_version and data.dataset_version.strip(), "Missing dataset version.")
    ids = [c.case_id for c in data.cases]
    require(all(x.strip() for x in ids) and len(set(ids)) == len(ids), "Invalid dataset case IDs.")
    require((len(ids), sum(c.answerable for c in data.cases)) in ((31, 31), (12, 6)),
            "Expected 31 answerable cases or the balanced 6+6 refusal set.")
    return data, sha256(raw).hexdigest()


def _validate_run(report: dict[str, Any]) -> dict[str, int]:
    cases = report["case_results"]
    answers = sum(bool((c.get("answer") or "").strip()) for c in cases)
    require(cases and answers == len(cases), f"Incomplete run: answers={answers}/{len(cases)}.")
    return {"case_count": len(cases), "answer_count": answers,
            "judge_count": sum(bool(c.get("llm_judge_metrics")) for c in cases)}


def validate_stored(stored: dict, settings: Settings | None = None, *, historical: bool = False) -> dict:
    row = RagEvaluationStoredReport.model_validate(stored, strict=True)
    report = row.report
    summary = report.summary
    config = summary.run_config
    require(config is not None, "Missing worker snapshot.")
    # December 15 reports predate space identity. Read them only for non-persisting analysis.
    added = {"embedding_identity", "measurement_mode"}
    legacy = historical and config.model_fields_set.isdisjoint(added)
    omitted = added if legacy else set()
    require(config.model_fields_set >= set(type(config).model_fields) - omitted, "Missing worker snapshot fields.")
    if not legacy:
        space = config.embedding_identity or {}
        require(config.measurement_mode == "end_to_end" and space.get("provider") in {"cloud", "local"}
                and space.get("model") == config.embedding_model, "Missing or invalid embedding identity.")
        if space["provider"] == "local":
            require(all(space.get(k) for k in ("revision", "dtype", "template", "normalization", "index_sha256",
                                               "endpoint_sha256")) and space.get("dimension") == 1024,
                    "Incomplete local embedding identity.")
    require(row.report_id.strip() and row.report_filename == f"{row.report_id}.json" and
            row.task_id and row.task_id.strip(), "Missing report or task identity.")
    require(re.fullmatch("[0-9a-f]{40}", row.code_commit or "") and
            re.fullmatch("[0-9a-f]{64}", row.workspace_fingerprint or ""), "Missing worker code identity.")
    dataset, digest = load_dataset(settings or get_settings(), row.dataset_path)
    require(digest == config.dataset_sha256 and dataset.dataset_version == summary.dataset_version
            and dataset.dataset_name == report.dataset_name == summary.dataset_name, "Dataset mismatch.")
    require(row.answer_mode == config.answer_mode == "generate" and config.vector_backend == "milvus",
            "Expected generated answers on Milvus.")
    require(row.llm_judge_mode == config.judge_mode == "off" and config.judge_model is None and
            summary.judge_provenance is None and summary.llm_judge_metrics is None, "Expected Judge off.")
    snapshot = config.model_dump(exclude={"dataset_sha256"} | omitted)
    snapshot.update(top_k=summary.top_k, dataset_path=row.dataset_path)
    comparable = dict(snapshot, dataset_version=summary.dataset_version, dataset_sha256=digest)
    require(not check_comparability(baseline_config=comparable, candidate_config=comparable,
                                    keys=[k for k in COMPARABILITY_KEYS if k not in omitted]),
            "Incomplete comparison configuration.")
    success = _validate_run(stored["report"])
    n = len(dataset.cases)
    require(summary.total_cases == len(report.case_results) == n, "Wrong case count.")
    for expected, case in zip(dataset.cases, report.case_results, strict=True):
        require(case.case_id == expected.case_id and case.query == expected.query and
                case.collection_id == config.application_collection_id and case.top_k == summary.top_k,
                "Unexpected case, order, collection or top_k.")
        require(case.answer_source == "generated" and case.answer_metrics and not case.llm_judge_metrics,
                "Missing generation or unexpected judge.")
        if expected.answerable:
            require(case.retrieved, "Empty retrieval for an answerable case.")
        require(all(item.chunk_id and item.score is not None and valid_number(abs(item.score)) for item in case.retrieved),
                "Invalid retrieval score or chunk.")
        if expected.relevant_evidence:
            require(case.evidence_metrics and case.relevant_evidence_ids ==
                    [e.evidence_id for e in expected.relevant_evidence], "Missing evidence measurements.")
            require(all(m.document_match_basis == "document_key" for m in case.evidence_metrics.matches
                        if m.matched), "Weak evidence match.")
        require(not expected.required_facts or case.answer_metrics.fact_completeness is not None,
                "Missing fact measurement.")
        require(not expected.forbidden_claims or case.answer_metrics.claim_correctness is not None,
                "Missing claim measurement.")
        abstention = score_abstention(answerable=expected.answerable, answer=case.answer)
        require(case.abstention_metrics and case.abstention_metrics.model_dump() ==
                dict(abstention.to_dict(), answerable=expected.answerable), "Invalid abstention decision.")
        t = case.latency_metrics
        require(t and t.llm_judge_ms is None and all(valid_number(v) for v in
                (t.retrieval_ms, t.context_build_ms, t.answer_generation_ms, t.answer_total_ms)),
                "Missing or invalid latency.")
        # Each component and the total are independently rounded to milliseconds at 3 decimals.
        require(abs(t.answer_total_ms - t.retrieval_ms - t.context_build_ms - t.answer_generation_ms)
                <= 0.002001, "Incorrect answer latency definition.")

    # Reuse the service's aggregators, including the exact percentile rule and label denominators.
    rebuilt = RagEvaluationService(None)._build_summary(
        dataset=dataset, case_results=report.case_results, summary_top_k=summary.top_k)
    for key in ("abstention_metrics", "answer_metrics", "evidence_metrics", "source_metrics", "latency_metrics"):
        require(getattr(summary, key) == getattr(rebuilt, key), f"Inconsistent {key}.")
    if n == 31:
        require(summary.source_metrics and summary.source_metrics.case_count == n and
                summary.evidence_metrics and summary.evidence_metrics.case_count == n and
                summary.answer_metrics.fact_completeness_case_count == n and
                summary.answer_metrics.claim_correctness_case_count == sum(bool(c.forbidden_claims) for c in dataset.cases),
                "Incomplete main dataset statistics.")
    success["abstention"] = summary.abstention_metrics.model_dump()
    return dict(report_id=row.report_id, task_id=row.task_id, code_commit=row.code_commit,
                workspace_fingerprint=row.workspace_fingerprint, dataset_version=summary.dataset_version,
                dataset_sha256=digest, config=snapshot, success=success, report_sha256=report_digest(stored["report"]))


def run_metadata(stored: dict, task_id: str, settings: Settings, commit: str,
                 collection_id: str, dataset_path: str) -> dict:
    meta = validate_stored(stored, settings)
    expected = _config_snapshot(settings, dataset_path=dataset_path, collection_id=collection_id)
    require(meta["task_id"] == task_id and meta["config"] == expected and
            meta["code_commit"] == commit and meta["workspace_fingerprint"] == workspace_fingerprint(),
            "Worker task, configuration or build differs from submitter.")
    return meta
