"""Exercise real report generation, persistence, freezing and gate with synthetic data."""
from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import count
import json
import sys

import pytest

from app.core.config import Settings
from app.core.request_context import reset_context, set_context
from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationRunRequest
from app.services.rag_evaluation_report_service import RagEvaluationReportService
from app.services.rag_evaluation_service import RagEvaluationService
from scripts import freeze_rag_baseline as freeze, check_release_gate as gate


class FakeRetrieval:
    def retrieve_with_timings(self, **kwargs):
        chunk = RetrievedChunk(document_id="doc", chunk_id="chunk", source_name="a.pdf",
                               source_path="a.pdf", chunk_index=0, score=0.9,
                               content="synthetic evidence", metadata={"page": 0, "document_key": "key"})
        return [chunk], dict(query_embedding_ms=1, dense_search_ms=1, keyword_search_ms=1,
                             fusion_ms=1, rerank_ms=1)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, data_dir=tmp_path, vector_backend="milvus",
                        openai_api_key="never-export", openai_base_url="https://example.test/v1")
    settings.ensure_directories()
    monkeypatch.setattr(freeze, "get_settings", lambda: settings)
    monkeypatch.setattr("app.services.rag_evaluation_report_service.worker_commit", lambda: "a" * 40)
    monkeypatch.setattr("scripts.release_validation.get_settings", lambda: settings)
    evaluator = RagEvaluationService(FakeRetrieval(), settings, answer_generator=lambda *_: "synthetic evidence")
    service = RagEvaluationReportService(settings, evaluator)
    for refusal in (True, False):
        cases = []
        for i in range(12 if refusal else 31):
            case = dict(case_id=f"q{i}", query=f"query {i}", answerable=not refusal or i >= 6)
            if case["answerable"]:
                case.update(expected_sources=["a.pdf"], relevant_evidence=[dict(
                    evidence_id="e", page_start=1, page_end=1, source_name="a.pdf", document_key="key",
                    text="synthetic evidence", relevance_grade=2)],
                    required_facts=[dict(fact_id="f", description="x", anchors=["synthetic"])],
                    forbidden_claims=[dict(claim_id="c", description="x", anchors=["incorrect"])])
            cases.append(case)
        name = "refusal" if refusal else "main"
        (settings.eval_data_dir / f"{name}.json").write_text(json.dumps(dict(
            dataset_name=name, dataset_version=f"{name}-v1", cases=cases)))

    ids = count()

    def make(ms=200, name="main"):
        task = f"task-{next(ids)}"
        tokens = set_context(task_id=task)
        clock = count(step=ms / 1000)
        monkeypatch.setattr("app.services.rag_evaluation_service.perf_counter", lambda: next(clock))
        try:
            stored = service.run_evaluation(RagEvaluationRunRequest(
                dataset_path=f"{name}.json", answer_mode="generate", collection_id="collection"
            )).model_dump(mode="json")
        finally:
            reset_context(tokens)
        metadata = freeze.run_metadata(stored, task, settings, "a" * 40, "collection", f"{name}.json")
        return stored, metadata

    return make, settings


def test_freeze_to_gate(runs, tmp_path, monkeypatch, capsys):
    make, settings = runs
    paths = []
    for ms in (100, 200, 300):
        stored, meta = make(ms)
        assert "never-export" not in json.dumps(meta)
        assert meta["config"]["judge_model"] is None
        path = tmp_path / meta["task_id"]
        path.write_text(json.dumps(meta))
        paths.append(str(path))
    baseline = tmp_path / "baseline.json"
    args = argparse.Namespace(metadata=paths, output=str(baseline))
    freeze.analyze(args, persist=False)
    assert not baseline.exists()
    freeze.analyze(args, persist=True)
    artifact = json.loads(baseline.read_text(encoding="utf8"))
    assert artifact["traceability"]["dataset_version"] == "main-v1"
    assert artifact["metrics"]["llm_judge_p95_ms"]["mean_ms"] is None
    assert artifact["metrics"]["product_retrieval_answer_p95_ms"]["mean_ms"] == 600
    assert len(artifact["quality_metrics"]) == 9
    capsys.readouterr()

    def check(candidate, exit_code, outcome):
        path = settings.eval_report_dir / candidate["report_filename"]
        path.write_text(json.dumps(candidate))
        monkeypatch.setattr(sys, "argv", ["gate", "--baseline", str(baseline), "--candidate", str(path), "--json"])
        assert gate.main() == exit_code
        verdict = json.loads(capsys.readouterr().out)
        assert verdict["outcome"] == outcome
        return verdict

    candidate, _ = make(400)
    assert len(check(candidate, 0, "pass")["metrics"]) == 10
    check(make(401)[0], 1, "regressed")
    degraded, _ = make()
    for case in degraded["report"]["case_results"]:
        case["answer_metrics"]["groundedness_score"] = 0
    answers = degraded["report"]["summary"]["answer_metrics"]
    answers.update(groundedness_score=0, groundedness_minus_claim_correctness=-1)
    assert any(m["name"] == "groundedness_score" and m["outcome"] == "regressed"
               for m in check(degraded, 1, "regressed")["metrics"])
    check(stored, 1, "unmeasurable")
    candidate["report"]["summary"]["run_config"]["answer_model"] = "different"
    check(candidate, 1, "incomparable")
    invalid, _ = make()
    invalid["report"]["case_results"][0]["answer"] = " "
    check(invalid, 1, "unmeasurable")
    del artifact["metrics"]["retrieval_p95_ms"]["sample_sigma_ms"]
    baseline.write_text(json.dumps(artifact))
    check(make()[0], 1, "unmeasurable")


def test_duplicate_or_incomplete_inputs_and_four_run_bypass(runs):
    make, _ = runs
    reports, metadata = map(list, zip(*(make() for _ in range(4))))
    assert freeze.build_baseline_artifact(reports=reports, run_metadata=metadata)["recommendation"]["extend_to_five_runs"]
    for mutate in ("duplicate", "task", "truncated", "empty", "case", "version", "count", "hash", "score"):
        items, meta = deepcopy(reports), deepcopy(metadata)
        report = items[0]["report"]
        cases = report["case_results"]
        if mutate == "duplicate":
            items[0], meta[0] = items[1], meta[1]
        elif mutate == "task":
            items[0]["task_id"] = items[1]["task_id"]
        elif mutate == "truncated":
            del cases[-2:]
        elif mutate == "empty":
            cases[0]["retrieved"] = []
        elif mutate == "case":
            cases[0]["case_id"] = cases[1]["case_id"]
        elif mutate == "version":
            del report["summary"]["dataset_version"]
        elif mutate == "count":
            report["summary"]["answer_metrics"]["case_count"] = 29
        elif mutate == "hash":
            meta[0]["dataset_sha256"] = "b" * 64
        else:
            cases[0]["retrieved"][0]["score"] = float("nan")
        with pytest.raises(ValueError):
            freeze.build_baseline_artifact(reports=items, run_metadata=meta)


def test_refusal_is_independent_and_requires_every_score(runs):
    make, _ = runs
    stored, meta = make(name="refusal")
    assert meta["dataset_version"] == "refusal-v1"
    assert meta["success"]["abstention"]["scored_case_count"] == 12
    assert meta["success"]["abstention"]["hallucinated_answer"] == 6
    assert meta["success"]["abstention"]["no_answer"] == 0
    stored["report"]["case_results"][0]["abstention_metrics"]["score"] = None
    with pytest.raises(ValueError):
        freeze.validate_stored(stored)


def test_submitter_rejects_worker_drift(runs):
    make, settings = runs
    stored, meta = make()
    settings.rag_context_max_chunks += 1
    with pytest.raises(ValueError):
        freeze.run_metadata(stored, meta["task_id"], settings, "a" * 40, "collection", "main.json")


def test_poll_timeout_identifies_task(monkeypatch):
    from types import SimpleNamespace
    task = SimpleNamespace(ready=lambda: False, id="stalled-task")
    monkeypatch.setattr(freeze, "perf_counter", iter((0, 2)).__next__)
    with pytest.raises(TimeoutError, match="stalled-task"):
        freeze.wait_for_task(task, 1)


def test_relabelled_candidate_is_reuse(runs):
    make, _ = runs
    reports, metadata = zip(*(make(ms) for ms in (100, 200, 300)))
    baseline = freeze.build_baseline_artifact(reports=list(reports), run_metadata=list(metadata))
    fake = dict(reports[0], task_id="new", report_id="new", report_filename="new.json")
    with pytest.raises(ValueError):
        gate.validate_candidate(baseline, fake)


def test_worker_checks_expected_configuration_before_inference(runs):
    make, settings = runs
    stored, meta = make()
    expected = {k: meta[k] for k in ("code_commit", "workspace_fingerprint", "dataset_version",
                                      "dataset_sha256", "config")}
    service = RagEvaluationReportService(settings, None)
    settings.openai_model = "different"
    with pytest.raises(ValueError, match="before inference"):
        service.run_evaluation(RagEvaluationRunRequest(dataset_path=stored["dataset_path"],
                               collection_id="collection", answer_mode="generate"), release_expected=expected)


def test_trusted_statement_requires_independent_speedup_and_refusal(runs, monkeypatch):
    from scripts.release_attestation import statement

    make, _ = runs

    def baseline(offset):
        reports, metadata = zip(*(make(ms + offset) for ms in (100, 200, 300)))
        return freeze.build_baseline_artifact(reports=list(reports), run_metadata=list(metadata))

    current = baseline(0)
    candidate, _ = make()
    refusal, _ = make(name="refusal")
    with pytest.raises(ValueError):
        statement(current, candidate, refusal, current, "a" * 40)
    old = baseline(500)
    old["traceability"]["code_commit"] = "b" * 40
    proof = statement(current, candidate, refusal, old, "a" * 40)
    assert proof["gate"] == "pass" and proof["speedup"] is True
    assert "query" not in json.dumps(proof)
    with pytest.raises(ValueError):
        statement(current, candidate, candidate, old, "a" * 40)


@pytest.mark.parametrize("pending", ["unacked", "unacked_index", "ready", "priority"])
def test_release_queue_checks_invisible_and_priority_deliveries(pending):
    from types import SimpleNamespace
    from app.workers.start import require_idle_broker

    broker = SimpleNamespace(
        hlen=lambda key: int(key == pending),
        zcard=lambda key: int(key == pending),
        llen=lambda key: int(key == b"evaluation" and pending == "ready"
                             or key == b"evaluation\x06\x163" and pending == "priority"),
    )
    with pytest.raises(ValueError, match="pending"):
        require_idle_broker(broker, "evaluation")
    pending = "empty"
    require_idle_broker(broker, "evaluation")


def test_release_image_checks_before_celery_consumes(monkeypatch):
    from pathlib import Path

    compose = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text()
    assert "command: python -m app.workers.start" in compose
    from app.workers import start

    events = []

    def blocked():
        events.append("checked")
        raise ValueError("pending")

    monkeypatch.setattr(start, "worker_commit", lambda: "a" * 40)
    monkeypatch.setattr(start, "check_broker", blocked)
    monkeypatch.setattr(start.os, "execvp", lambda command, args: events.append(command))
    with pytest.raises(ValueError, match="pending"):
        start.main()
    assert events == ["checked"]
    monkeypatch.setattr(start, "check_broker", lambda: events.append("empty"))
    start.main()
    assert events == ["checked", "empty", "celery"]
    monkeypatch.setattr(start, "worker_commit", lambda: None)
    start.main()
    assert events == ["checked", "empty", "celery", "celery"]


def test_analyze_diagnostics_block_freeze_and_redact(runs, tmp_path, monkeypatch, capsys):
    make, settings = runs
    args = []
    for ms in (100, 200, 300):
        stored, meta = make(ms)
        if ms == 200:
            stored["report"]["case_results"][0]["retrieved"][0]["score"] = 0.900001
            (settings.eval_report_dir / stored["report_filename"]).write_text(json.dumps(stored))
            meta.update(freeze.validate_stored(stored))
        path = tmp_path / meta["task_id"]
        path.write_text(json.dumps(meta))
        args.extend(["--metadata", str(path)])
    target = tmp_path / "diagnosis.json"
    monkeypatch.setattr(sys, "argv", ["cli", "analyze", *args, "--diagnostics", str(target)])
    with pytest.raises(SystemExit) as exc:
        freeze.main()
    assert exc.value.code == 1
    raw = target.read_text()
    assert json.loads(raw)["score_cases"] == 1
    stdout, stderr = capsys.readouterr()
    assert "Deterministic retrieval results differ" in stderr
    for secret in ("query 0", "synthetic evidence", "never-export", "a.pdf"):
        assert secret not in raw + stdout + stderr
    baseline = tmp_path / "baseline.json"
    with pytest.raises(RuntimeError, match="Deterministic"):
        freeze.analyze(freeze.build_parser().parse_args(["freeze", *args, "--output", str(baseline)]),
                       persist=True)
    assert not baseline.exists()


def test_offline_or_missing_identity_cannot_be_released(runs):
    make, _ = runs
    stored, _ = make()
    snapshot = stored["report"]["summary"]["run_config"]
    snapshot["measurement_mode"] = "retrieval_only"
    with pytest.raises(ValueError):
        freeze.validate_stored(stored)
    snapshot["measurement_mode"] = "end_to_end"
    snapshot.pop("embedding_identity", None)
    with pytest.raises(ValueError):
        freeze.validate_stored(stored)


def test_snapshot_rechecked_before_paid_inference(runs, monkeypatch):
    from app.core.config import LOCAL_COLLECTION
    from app.rag.run_identity import release_config, workspace_fingerprint
    make, settings = runs
    stored, meta = make()
    settings.embedding_provider = "local"
    settings.milvus_collection = LOCAL_COLLECTION
    settings.embedding_index_sha256 = "a"*64
    config = release_config(settings, dataset_path=stored["dataset_path"], collection_id="collection")
    expected = dict(code_commit="a"*40, workspace_fingerprint=workspace_fingerprint(),
                    dataset_version=meta["dataset_version"], dataset_sha256=meta["dataset_sha256"], config=config)
    monkeypatch.setattr("app.vectorstores.milvus_store.MilvusVectorStoreBackend.index_digest",
                        lambda *args: "b"*64)
    with pytest.raises(ValueError, match="snapshot"):
        RagEvaluationReportService(settings, None).run_evaluation(
            RagEvaluationRunRequest(dataset_path=stored["dataset_path"], collection_id="collection",
                                    answer_mode="generate"), release_expected=expected)


def test_local_generate_baseline_is_separate_from_cloud(runs):
    from app.core.config import LOCAL_COLLECTION

    make, settings = runs
    cloud, _ = make()
    settings.embedding_provider = "local"
    settings.milvus_collection = LOCAL_COLLECTION
    settings.embedding_index_sha256 = "a" * 64
    reports, metadata = zip(*(make(ms) for ms in (100, 200, 300)))
    baseline = freeze.build_baseline_artifact(reports=list(reports), run_metadata=list(metadata))
    assert baseline["traceability"]["config"]["embedding_identity"]["provider"] == "local"
    assert reports[0]["report"]["summary"]["run_config"] != cloud["report"]["summary"]["run_config"]
