"""The Judge must be a different model from the one being judged.

Before this, an unset RAG_EVAL_LLM_JUDGE_MODEL silently fell back to openai_model, so the
answer model graded its own work. Measured effect on the frozen baseline: judge
groundedness 0.976-0.987 against a deterministic 0.53, with 11 of 15 cases scoring a flat
1.0 (proces.md D5). Self-evaluation is not a degraded signal, it is a misleading one, so
the fallback is removed rather than warned about.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.exceptions import ServiceUnavailableError
from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


class FakeVectorStoreService:
    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def similarity_search_by_vector(self, *, collection_id, query_vector, top_k, score_threshold=0.0):
        return [
            RetrievedChunk(
                document_id="doc-1",
                chunk_id="doc-1-0",
                source_name="handbook.pdf",
                source_path="raw/handbook.pdf",
                chunk_index=0,
                score=0.9,
                content="员工年假制度包含年假天数与审批流程。",
                metadata={"page": 0},
            )
        ]

    def similarity_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return self.similarity_search_by_vector(
            collection_id=collection_id, query_vector=[], top_k=top_k
        )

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
        rag_eval_llm_judge_model=None,
        rag_eval_llm_max_retries=0,
        rag_eval_llm_retry_base_seconds=0.0,
        openai_api_key="test-key",
        openai_model="answer-model",
        openai_base_url="http://localhost",
        observability_tracing_enabled=False,
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


def build_service(settings: SimpleNamespace, *, llm_judge_evaluator=None) -> RagEvaluationService:
    return RagEvaluationService(
        retrieval_service=RetrievalService(
            vector_store_service=FakeVectorStoreService(), settings=settings
        ),
        settings=settings,
        llm_judge_evaluator=llm_judge_evaluator,
    )


def dataset() -> RagEvaluationDataset:
    return RagEvaluationDataset.model_validate(
        {
            "dataset_name": "judge-eval",
            "default_collection_id": "collection-1",
            "cases": [
                {
                    "case_id": "case-1",
                    "query": "员工年假制度是什么？",
                    "expected_sources": ["handbook.pdf"],
                    "candidate_answer": "年假制度包含天数与审批流程。",
                    "reference_answer": "年假制度包含年假天数与审批流程。",
                }
            ],
        }
    )


def test_unset_judge_model_never_falls_back_to_the_answer_model() -> None:
    service = build_service(make_settings(rag_eval_llm_judge_model=None))

    with pytest.raises(ServiceUnavailableError) as excinfo:
        service._get_judge_llm()

    assert excinfo.value.code == "RAG_EVAL_JUDGE_MODEL_REQUIRED"


def test_judge_model_identical_to_answer_model_is_rejected() -> None:
    """Setting the same name explicitly is still self-evaluation."""
    service = build_service(
        make_settings(rag_eval_llm_judge_model="answer-model", openai_model="answer-model")
    )

    with pytest.raises(ServiceUnavailableError) as excinfo:
        service._get_judge_llm()

    assert excinfo.value.code == "RAG_EVAL_JUDGE_MODEL_NOT_INDEPENDENT"


def test_distinct_judge_model_is_accepted() -> None:
    service = build_service(
        make_settings(rag_eval_llm_judge_model="judge-model", openai_model="answer-model")
    )

    llm = service._get_judge_llm()

    assert llm.model_name == "judge-model"


def test_auto_mode_skips_and_notes_when_no_independent_judge_is_configured() -> None:
    service = build_service(make_settings(rag_eval_llm_judge_model=None))

    report = service.evaluate_retrieval_dataset(
        dataset(), answer_mode="dataset", llm_judge_mode="auto"
    )
    case = report.case_results[0]

    assert case.llm_judge_metrics is None
    assert any("judge" in note.lower() for note in case.notes)
    # The deterministic answer metrics must survive a skipped judge.
    assert case.answer_metrics is not None


def test_require_mode_fails_loudly_when_no_independent_judge_is_configured() -> None:
    service = build_service(make_settings(rag_eval_llm_judge_model=None))

    with pytest.raises(ServiceUnavailableError):
        service.evaluate_retrieval_dataset(
            dataset(), answer_mode="dataset", llm_judge_mode="require"
        )


def test_injected_evaluator_bypasses_the_model_check() -> None:
    """A custom evaluator is the caller's own judge; independence is theirs to guarantee."""

    def evaluator(payload: dict) -> dict:
        return {
            "overall_score": 0.8,
            "groundedness_score": 0.8,
            "relevance_score": 0.8,
            "completeness_score": 0.8,
            "factual_consistency_score": 0.8,
            "strengths": [],
            "weaknesses": [],
            "rationale": "injected",
        }

    service = build_service(
        make_settings(rag_eval_llm_judge_model=None), llm_judge_evaluator=evaluator
    )

    report = service.evaluate_retrieval_dataset(
        dataset(), answer_mode="dataset", llm_judge_mode="require"
    )

    assert report.case_results[0].llm_judge_metrics.overall_score == 0.8


class StubJudgeLLM:
    """Stands in for the judge model so the real prompt and provenance path is exercised."""

    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    def invoke(self, messages):
        self.system_prompts.append(str(messages[0].content))
        return SimpleNamespace(
            content=(
                '{"overall_score": 0.7, "groundedness_score": 0.7, "relevance_score": 0.7,'
                ' "completeness_score": 0.7, "factual_consistency_score": 0.7,'
                ' "strengths": [], "weaknesses": [], "rationale": "stub"}'
            )
        )


def test_report_records_both_models_and_the_prompt_version() -> None:
    from app.rag.judge_rubric import JUDGE_PROMPT_VERSION

    service = build_service(make_settings(rag_eval_llm_judge_model="judge-model"))
    stub = StubJudgeLLM()
    service._judge_llm = stub

    report = service.evaluate_retrieval_dataset(
        dataset(), answer_mode="dataset", llm_judge_mode="require"
    )

    provenance = report.summary.judge_provenance
    assert provenance is not None
    assert provenance.answer_model == "answer-model"
    assert provenance.judge_model == "judge-model"
    assert provenance.judge_prompt_version == JUDGE_PROMPT_VERSION
    assert provenance.models_are_independent is True
    assert provenance.evaluated_at


def test_judge_call_uses_the_versioned_rubric() -> None:
    """The graded call must carry the pinned rubric, not an ad-hoc instruction."""
    service = build_service(make_settings(rag_eval_llm_judge_model="judge-model"))
    stub = StubJudgeLLM()
    service._judge_llm = stub

    service.evaluate_retrieval_dataset(dataset(), answer_mode="dataset", llm_judge_mode="require")

    assert stub.system_prompts
    prompt = stub.system_prompts[0]
    # Anchors that exist specifically to stop the judge saturating at 1.0.
    assert "1.0 is reserved" in prompt
    assert "unsupported_elaboration_penalty" in prompt
    assert "You did not write the" in prompt


def test_provenance_marks_a_custom_evaluator_rather_than_claiming_a_model() -> None:
    def evaluator(payload: dict) -> dict:
        return {
            "overall_score": 0.5,
            "groundedness_score": 0.5,
            "relevance_score": 0.5,
            "completeness_score": 0.5,
            "factual_consistency_score": 0.5,
            "strengths": [],
            "weaknesses": [],
            "rationale": "injected",
        }

    service = build_service(
        make_settings(rag_eval_llm_judge_model=None), llm_judge_evaluator=evaluator
    )

    report = service.evaluate_retrieval_dataset(
        dataset(), answer_mode="dataset", llm_judge_mode="require"
    )

    provenance = report.summary.judge_provenance
    assert provenance.judge_model == "custom-evaluator"
    # Independence of an injected evaluator cannot be verified from here.
    assert provenance.models_are_independent is None
