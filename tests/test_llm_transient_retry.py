"""Transient upstream failures must be retried; persistent ones must still surface.

The judge may be a far slower model than the answer model — a 550B free-tier model behind a
relay queues for a long time and returns APITimeoutError, not 429. A retry policy that only
recognises rate limits leaves those runs to die on the first hiccup, while a hardcoded 60s
timeout gives such a model no chance to answer at all.

Retrying a timeout is not masking a defect: the request never produced a result, so there is
nothing being papered over. What would be masking is swallowing a persistent failure, so the
error is still raised once the retries are exhausted.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai
import pytest

from app.schemas.chat import RetrievedChunk
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


class FakeVectorStoreService:
    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3]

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


def timeout_error() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=httpx.Request("POST", "http://localhost/v1"))


def make_response(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code=status_code, request=httpx.Request("POST", "http://localhost/v1")
    )


def test_timeout_is_retried_and_then_succeeds() -> None:
    service = build_service(make_settings())
    attempts = {"count": 0}
    notes: list[str] = []

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise timeout_error()
        return "done"

    result = service._run_with_rate_limit_retry(
        operation=operation, operation_name="judge", notes=notes
    )

    assert result == "done"
    assert attempts["count"] == 3
    assert len(notes) == 2
    assert all("timeout" in note.lower() for note in notes)


def test_gateway_errors_from_a_relay_are_retried() -> None:
    """502/503 from a relay are transient queueing, not a rejected request."""
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise openai.APIStatusError(
                "bad gateway", response=make_response(502), body=None
            )
        return "done"

    result = service._run_with_rate_limit_retry(
        operation=operation, operation_name="judge", notes=[]
    )

    assert result == "done"
    assert attempts["count"] == 2


def test_connection_errors_are_retried() -> None:
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://x/v1"))
        return "done"

    assert (
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
        == "done"
    )
    assert attempts["count"] == 2


def test_persistent_timeout_is_raised_after_retries_are_exhausted() -> None:
    """A run that never succeeds must fail, not return a fabricated result."""
    service = build_service(make_settings(rag_eval_llm_max_retries=2))

    def operation() -> str:
        raise timeout_error()

    with pytest.raises(openai.APITimeoutError):
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )


def test_error_carried_in_a_200_response_body_is_retried() -> None:
    """Relays often answer HTTP 200 with the real error inside the body.

    langchain_openai surfaces that as a bare ValueError holding the payload dict, so it has
    no status_code attribute to inspect.
    """
    service = build_service(make_settings())
    attempts = {"count": 0}
    notes: list[str] = []

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ValueError(
                {
                    "message": "Upstream error from Nvidia: Service temporarily overloaded",
                    "code": 502,
                }
            )
        return "done"

    result = service._run_with_rate_limit_retry(
        operation=operation, operation_name="judge", notes=notes
    )

    assert result == "done"
    assert attempts["count"] == 2
    assert "502" in notes[0]


def test_overload_wording_without_a_code_is_retried() -> None:
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ValueError({"message": "Service temporarily overloaded, please try again"})
        return "done"

    assert (
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
        == "done"
    )
    assert attempts["count"] == 2


def test_client_error_in_a_response_body_is_not_retried() -> None:
    """A 4xx in the body is still deterministic; retrying it wastes quota."""
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        raise ValueError({"message": "model not found", "code": 404})

    with pytest.raises(ValueError):
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
    assert attempts["count"] == 1


def test_unrelated_value_error_is_not_retried() -> None:
    """Retry must key on a recognised upstream payload, not on ValueError as a type."""
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        raise ValueError("LLM judge did not return valid JSON.")

    with pytest.raises(ValueError):
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
    assert attempts["count"] == 1


def test_rate_limit_in_a_response_body_is_retried() -> None:
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ValueError({"message": "rate limit exceeded", "code": 429})
        return "done"

    assert (
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
        == "done"
    )
    assert attempts["count"] == 2


def test_bad_request_is_not_retried() -> None:
    """A 400 is deterministic; retrying it only wastes quota."""
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        raise openai.BadRequestError(
            "unsupported encoding_format", response=make_response(400), body=None
        )

    with pytest.raises(openai.BadRequestError):
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
    assert attempts["count"] == 1


def test_exhausted_daily_quota_fails_fast_instead_of_retrying() -> None:
    """A daily quota with zero remaining will not recover inside a retry window.

    Backing off exponentially against a limit that resets hours later only delays the same
    failure while hiding its cause, so it is raised immediately.
    """
    service = build_service(make_settings(rag_eval_llm_max_retries=5))
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        raise openai.RateLimitError(
            "Rate limit exceeded: free-models-per-day",
            response=make_response(429),
            body={
                "error": {
                    "message": "Rate limit exceeded: free-models-per-day",
                    "code": 429,
                    "metadata": {
                        "headers": {"X-RateLimit-Remaining": "0"},
                        "limit_source": "openrouter_free_tier_daily",
                    },
                }
            },
        )

    with pytest.raises(openai.RateLimitError):
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
    assert attempts["count"] == 1


def test_short_window_rate_limit_is_still_retried() -> None:
    """Per-minute limits do recover quickly, so those must keep retrying."""
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise openai.RateLimitError(
                "Rate limit exceeded: requests per minute",
                response=make_response(429),
                body={"error": {"message": "Rate limit exceeded: requests per minute"}},
            )
        return "done"

    assert (
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
        == "done"
    )
    assert attempts["count"] == 2


def test_quota_exhaustion_is_recognised_from_the_message_alone() -> None:
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        raise ValueError(
            {"message": "insufficient credits, purchase credits to continue", "code": 429}
        )

    with pytest.raises(ValueError):
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
    assert attempts["count"] == 1


def test_rate_limit_retry_still_works() -> None:
    service = build_service(make_settings())
    attempts = {"count": 0}

    def operation() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("HTTP 429 rate limit")
        return "done"

    assert (
        service._run_with_rate_limit_retry(
            operation=operation, operation_name="judge", notes=[]
        )
        == "done"
    )
    assert attempts["count"] == 2


def test_judge_timeout_is_configured_separately_from_the_answer_model() -> None:
    """A slow judge must not be limited by the answer model's timeout."""
    service = build_service(
        make_settings(rag_eval_answer_timeout_seconds=60, rag_eval_judge_timeout_seconds=300)
    )

    assert service._get_judge_llm().request_timeout == 300
    assert service._get_answer_llm().request_timeout == 60


def test_timeouts_fall_back_to_a_default_when_settings_omit_them() -> None:
    settings = make_settings()
    del settings.rag_eval_answer_timeout_seconds
    del settings.rag_eval_judge_timeout_seconds
    service = build_service(settings)

    assert service._get_judge_llm().request_timeout
    assert service._get_answer_llm().request_timeout


def test_public_judge_entry_point_applies_retry() -> None:
    """Callers must not have to reach into a private method to get retry behaviour."""
    service = build_service(make_settings())
    attempts = {"count": 0}

    class StubLLM:
        def invoke(self, messages):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise timeout_error()
            return SimpleNamespace(
                content=(
                    '{"overall_score": 0.6, "groundedness_score": 0.6, "relevance_score": 0.6,'
                    ' "completeness_score": 0.6, "factual_consistency_score": 0.6,'
                    ' "strengths": [], "weaknesses": [], "rationale": "stub"}'
                )
            )

    service._judge_llm = StubLLM()
    notes: list[str] = []

    metrics = service.judge_answer(
        query="问题",
        answer="答案",
        retrieved_chunks=[
            RetrievedChunk(
                document_id="d",
                chunk_id="d-0",
                source_name="s.pdf",
                source_path="raw/s.pdf",
                chunk_index=0,
                score=0.9,
                content="内容",
                metadata={},
            )
        ],
        reference_answer="参考",
        notes=notes,
    )

    assert metrics.overall_score == 0.6
    assert attempts["count"] == 2
    assert notes
