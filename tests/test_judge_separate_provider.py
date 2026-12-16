"""The judge must be able to live on a different provider from the answer model.

§7.1 asks for a different model family and, where possible, a different provider. That was
impossible while the judge shared openai_base_url and openai_api_key with the answer model:
one endpoint can only serve one provider. Sharing them also couples billing, so a judge run
draws on whatever account the answer model uses.

Separate judge credentials fall back to the shared ones when unset, so existing
single-provider setups keep working unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.exceptions import ServiceUnavailableError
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
        rag_eval_llm_max_retries=0,
        rag_eval_llm_retry_base_seconds=0.0,
        rag_eval_answer_timeout_seconds=60,
        rag_eval_judge_timeout_seconds=300,
        openai_api_key="relay-key",
        openai_base_url="https://openrouter.ai/api/v1",
        openai_model="stealth/ox-alpha",
        rag_eval_llm_judge_model="deepseek-v4-flash",
        rag_eval_llm_judge_base_url="https://api.deepseek.com",
        rag_eval_llm_judge_api_key="deepseek-key",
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


def test_judge_uses_its_own_base_url_and_key() -> None:
    service = build_service(make_settings())

    judge = service._get_judge_llm()

    assert judge.model_name == "deepseek-v4-flash"
    assert str(judge.openai_api_base) == "https://api.deepseek.com"
    assert judge.openai_api_key.get_secret_value() == "deepseek-key"


def test_answer_model_keeps_the_shared_credentials() -> None:
    """Separating the judge must not move the answer model off its own provider."""
    service = build_service(make_settings())

    answer = service._get_answer_llm()

    assert answer.model_name == "stealth/ox-alpha"
    assert str(answer.openai_api_base) == "https://openrouter.ai/api/v1"
    assert answer.openai_api_key.get_secret_value() == "relay-key"


def test_judge_falls_back_to_shared_credentials_when_not_configured() -> None:
    """Single-provider setups must keep working without the new settings."""
    service = build_service(
        make_settings(
            rag_eval_llm_judge_base_url=None,
            rag_eval_llm_judge_api_key=None,
            rag_eval_llm_judge_model="some-other-model",
        )
    )

    judge = service._get_judge_llm()

    assert str(judge.openai_api_base) == "https://openrouter.ai/api/v1"
    assert judge.openai_api_key.get_secret_value() == "relay-key"


def test_same_model_name_on_a_different_provider_is_allowed() -> None:
    """deepseek-v4-flash on DeepSeek is not the same deployment as on a relay."""
    service = build_service(
        make_settings(
            openai_model="deepseek-v4-flash",
            rag_eval_llm_judge_model="deepseek-v4-flash",
            rag_eval_llm_judge_base_url="https://api.deepseek.com",
        )
    )

    judge = service._get_judge_llm()

    assert judge.model_name == "deepseek-v4-flash"


def test_same_model_on_the_same_provider_is_still_rejected() -> None:
    """That is self-evaluation, which is what the independence check exists to stop."""
    service = build_service(
        make_settings(
            openai_model="deepseek-v4-flash",
            rag_eval_llm_judge_model="deepseek-v4-flash",
            rag_eval_llm_judge_base_url=None,
            rag_eval_llm_judge_api_key=None,
        )
    )

    with pytest.raises(ServiceUnavailableError) as excinfo:
        service._get_judge_llm()

    assert excinfo.value.code == "RAG_EVAL_JUDGE_MODEL_NOT_INDEPENDENT"


def test_missing_judge_key_is_reported_against_the_judge_setting() -> None:
    """A shared-key error message would send the reader to the wrong setting."""
    service = build_service(
        make_settings(
            openai_api_key=None,
            rag_eval_llm_judge_api_key=None,
        )
    )

    with pytest.raises(ServiceUnavailableError) as excinfo:
        service._get_judge_llm()

    assert "JUDGE" in excinfo.value.code or "judge" in excinfo.value.message.lower()


def test_a_different_judge_endpoint_requires_its_own_key() -> None:
    """Falling back would send one provider's credential to another provider.

    That fails the request at best, and at worst bills or exposes the wrong account, so the
    key must be explicit once the endpoint differs.
    """
    service = build_service(make_settings(rag_eval_llm_judge_api_key=None))

    with pytest.raises(ServiceUnavailableError) as excinfo:
        service._get_judge_llm()

    assert excinfo.value.code == "RAG_EVAL_JUDGE_API_KEY_MISSING"
    assert "RAG_EVAL_LLM_JUDGE_API_KEY" in excinfo.value.message


def test_same_endpoint_may_still_reuse_the_shared_key() -> None:
    """Reuse is only safe when the judge talks to the same provider."""
    service = build_service(
        make_settings(
            rag_eval_llm_judge_base_url="https://openrouter.ai/api/v1",
            rag_eval_llm_judge_api_key=None,
            rag_eval_llm_judge_model="some-other-model",
        )
    )

    judge = service._get_judge_llm()

    assert judge.openai_api_key.get_secret_value() == "relay-key"


def test_judge_key_alone_is_enough_when_the_shared_key_is_absent() -> None:
    """The judge provider may be configured even if the answer provider is not."""
    service = build_service(make_settings(openai_api_key=None))

    judge = service._get_judge_llm()

    assert judge.openai_api_key.get_secret_value() == "deepseek-key"


def test_provenance_records_the_judge_provider() -> None:
    service = build_service(make_settings())

    provenance = service._build_judge_provenance(evaluated_at="2026-08-25T00:00:00+00:00")

    assert provenance.judge_model == "deepseek-v4-flash"
    assert provenance.judge_base_url == "https://api.deepseek.com"
    assert provenance.answer_base_url == "https://openrouter.ai/api/v1"
    assert provenance.providers_are_independent is True


def test_provenance_marks_shared_provider_when_no_judge_endpoint_is_set() -> None:
    service = build_service(
        make_settings(rag_eval_llm_judge_base_url=None, rag_eval_llm_judge_api_key=None)
    )

    provenance = service._build_judge_provenance(evaluated_at="2026-08-25T00:00:00+00:00")

    assert provenance.providers_are_independent is False
