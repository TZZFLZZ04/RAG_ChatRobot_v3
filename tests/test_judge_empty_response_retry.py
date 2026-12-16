"""An empty judge response yielded no result, so it is retried like a dropped request.

Observed on OpenRouter: the judge intermittently returns a response whose content is an
empty string. That is indistinguishable from a dropped response — the model produced
nothing — so retrying invents nothing and a bounded retry is the right handling.

A malformed-but-present response is treated differently: the model did answer, and at
temperature 0 a retry is unlikely to change it, so that fails fast with the raw text
attached for diagnosis.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.exceptions import EmptyJudgeResponseError
from app.schemas.chat import RetrievedChunk
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


class FakeVectorStoreService:
    def embed_query(self, query: str) -> list[float]:
        return [0.1]

    def similarity_search_by_vector(self, *, collection_id, query_vector, top_k, score_threshold=0.0):
        return []

    def similarity_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return []

    def keyword_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return []


def make_settings(**overrides) -> SimpleNamespace:
    settings = SimpleNamespace(
        rag_top_k=5,
        rag_score_threshold=0.0,
        rag_use_hybrid_search=False,
        rag_use_rerank=False,
        rag_hybrid_candidate_multiplier=1,
        rag_hybrid_rrf_k=60,
        rag_keyword_score_threshold=0.2,
        rag_max_context_chars=8000,
        rag_context_max_chunks=12,
        rag_eval_llm_judge_model="judge-model",
        rag_eval_llm_max_retries=3,
        rag_eval_llm_retry_base_seconds=0.0,
        rag_eval_answer_timeout_seconds=60,
        rag_eval_judge_timeout_seconds=300,
        openai_api_key="test-key",
        openai_model="answer-model",
        openai_base_url="http://localhost",
        observability_tracing_enabled=False,
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


def build_service(settings: SimpleNamespace) -> RagEvaluationService:
    return RagEvaluationService(
        retrieval_service=RetrievalService(
            vector_store_service=FakeVectorStoreService(), settings=settings
        ),
        settings=settings,
    )


VALID_JSON = (
    '{"overall_score": 0.7, "groundedness_score": 0.7, "relevance_score": 0.7,'
    ' "completeness_score": 0.7, "factual_consistency_score": 0.7,'
    ' "strengths": [], "weaknesses": [], "rationale": "ok"}'
)


def chunk() -> RetrievedChunk:
    return RetrievedChunk(
        document_id="d",
        chunk_id="d-0",
        source_name="s.pdf",
        source_path="raw/s.pdf",
        chunk_index=0,
        score=0.9,
        content="内容",
        metadata={},
    )


def test_empty_response_raises_a_dedicated_error_type() -> None:
    """A dedicated type lets the retry classifier recognise it without string matching."""
    service = build_service(make_settings())

    with pytest.raises(EmptyJudgeResponseError):
        service._parse_llm_judge_response("")


def test_whitespace_only_response_is_also_treated_as_empty() -> None:
    service = build_service(make_settings())

    with pytest.raises(EmptyJudgeResponseError):
        service._parse_llm_judge_response("   \n\t  ")


def test_empty_response_is_retried_and_then_succeeds() -> None:
    service = build_service(make_settings())
    attempts = {"count": 0}

    class StubLLM:
        def invoke(self, messages):
            attempts["count"] += 1
            content = "" if attempts["count"] < 3 else VALID_JSON
            return SimpleNamespace(content=content)

    service._judge_llm = StubLLM()
    notes: list[str] = []

    metrics = service.judge_answer(
        query="问题", answer="答案", retrieved_chunks=[chunk()], notes=notes
    )

    assert metrics.overall_score == 0.7
    assert attempts["count"] == 3
    assert len(notes) == 2
    assert all("empty" in note.lower() for note in notes)


def test_persistently_empty_response_fails_after_the_retry_budget() -> None:
    """Retrying forever would hide a judge that never answers."""
    service = build_service(make_settings(rag_eval_llm_max_retries=2))
    attempts = {"count": 0}

    class StubLLM:
        def invoke(self, messages):
            attempts["count"] += 1
            return SimpleNamespace(content="")

    service._judge_llm = StubLLM()

    with pytest.raises(EmptyJudgeResponseError):
        service.judge_answer(query="问题", answer="答案", retrieved_chunks=[chunk()])
    assert attempts["count"] == 3


def test_malformed_but_present_response_is_not_retried() -> None:
    """The model did answer; at temperature 0 a retry would repeat the same output."""
    service = build_service(make_settings())
    attempts = {"count": 0}

    class StubLLM:
        def invoke(self, messages):
            attempts["count"] += 1
            return SimpleNamespace(content="I cannot evaluate this answer.")

    service._judge_llm = StubLLM()

    with pytest.raises(ValueError) as excinfo:
        service.judge_answer(query="问题", answer="答案", retrieved_chunks=[chunk()])

    assert attempts["count"] == 1
    assert "cannot evaluate" in str(excinfo.value)


def test_empty_response_error_is_classified_as_transient() -> None:
    assert (
        RagEvaluationService._transient_failure_kind(EmptyJudgeResponseError("empty"))
        is not None
    )


def test_malformed_json_error_is_not_classified_as_transient() -> None:
    assert (
        RagEvaluationService._transient_failure_kind(
            ValueError("LLM judge did not return valid JSON. Raw response: prose")
        )
        is None
    )
