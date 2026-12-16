from __future__ import annotations

import json

import pytest

from app.core.config import Settings, LOCAL_COLLECTION
from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset
from app.services.rag_evaluation_service import RagEvaluationService
from scripts.local_track import Capture, retrieval_round, repeat, run_cases
from scripts.release_validation import validate_stored


class FakeStore:
    def __init__(self):
        self.calls = self.searches = 0
        self.last_metrics = dict(model_ms=1., encode_ms=2., client_ms=3., tokens=5)

    def embed_query(self, query):
        self.calls += 1
        return [1.] + [0.]*1023

    def similarity_search_by_vector(self, **kwargs):
        self.searches += 1
        return [RetrievedChunk(chunk_id=str(i), source_name="private.pdf", source_path="secret",
                               document_id="doc", chunk_index=i, content=f"private passage {i}", score=1./(i+1),
                               metadata={"document_key": "doc", "page": 0}) for i in range(60)]

    def keyword_search(self, **kwargs):
        return []


def settings():
    return Settings(_env_file=None, embedding_provider="local", vector_backend="milvus",
                    milvus_collection=LOCAL_COLLECTION, openai_api_key=None)


def test_retrieval_only_cannot_generate_or_ship_text(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("attempted LLM")
    monkeypatch.setattr("app.services.rag_evaluation_service.ChatOpenAI", fail)
    data = RagEvaluationDataset.model_validate(dict(dataset_name="d", cases=[dict(
        case_id="one", query="private question", expected_sources=["private.pdf"],
        candidate_answer="forbidden", relevant_evidence=[dict(evidence_id="ev", page_start=1,
        page_end=1, document_key="doc", source_name="private.pdf", text="private passage 0", relevance_grade=2)])]))
    store = FakeStore()
    capture = Capture(store, settings())
    result = retrieval_round(data, capture, store, "collection")
    assert store.calls == 1 and store.searches == 1
    assert result["measurement_mode"] == "retrieval_only"
    assert result["answer_metrics"] is None and result["abstention_metrics"] is None
    assert "private" not in json.dumps(result) and "secret" not in json.dumps(result)
    with pytest.raises(ValueError):
        validate_stored(result)
    with pytest.raises(ValueError):
        retrieval_round(data, Capture(store, Settings(_env_file=None)), store, "collection")


def test_live_queries_and_fixed_replays_are_separate():
    store = FakeStore()
    result = repeat("test", store, store, settings(), "c", count=2)
    assert store.calls == 2 and store.searches == 10
    assert result[0]["vector_sha256"] == result[1]["vector_sha256"]
    assert result[1]["max_abs"] == 0.
    assert len(result[0]["replays"]) == 5
    assert len({x["context"] for x in result[0]["replays"]}) == 1
    assert "retrieval_ms" not in json.dumps(result)


def test_failed_attempt_is_recorded_without_raw_exception(tmp_path):
    def fail():
        raise ValueError("confidential")
    with pytest.raises(ValueError):
        run_cases(tmp_path, "synthetic", fail, {"model": "fake"})
    path, = tmp_path.glob("*.json")
    assert json.loads(path.read_text())["status"] == "failed"
    assert "confidential" not in path.read_text()

def test_exact_stage_comparison_rejects_duplicate_and_tamper(tmp_path):
    from scripts.local_track import compare_rounds
    from app.rag.run_identity import report_digest

    runs = []
    for i in range(3):
        result = dict(measurement_mode="retrieval_only", cases=[
            dict(case_id="test", stages=dict(final=dict(members="a", order="b", scores=str(i)), context="x"))])
        runs.append(run_cases(tmp_path, f"main{i+1}", lambda: result, dict(measurement_mode="retrieval_only")))
    diff = compare_rounds(runs)
    assert diff == {"test": ["final.scores"]}
    with pytest.raises(ValueError):
        compare_rounds([runs[0]] * 3)
    runs[0]["result"]["cases"][0]["case_id"] = "other"
    with pytest.raises(ValueError, match="digest"):
        compare_rounds(runs)
    runs[0]["sha256"] = report_digest({k:v for k,v in runs[0].items() if k!="sha256"})
    with pytest.raises(ValueError, match="case"):
        compare_rounds(runs)
