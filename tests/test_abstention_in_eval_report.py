"""Abstention scoring must reach the report, not just exist as a helper.

Phase 6 needs abstention accuracy to be a reportable metric so a refusal set can be
evaluated. It is computed for every case because refusing an answerable question is its own
failure mode, and the summary keeps the four outcomes separate so a shortfall points at
which direction to fix.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


class FakeVectorStoreService:
    def embed_query(self, query: str) -> list[float]:
        return [0.1]

    def similarity_search_by_vector(self, *, collection_id, query_vector, top_k, score_threshold=0.0):
        return [
            RetrievedChunk(
                document_id="d",
                chunk_id="d-0",
                source_name="handbook.pdf",
                source_path="raw/handbook.pdf",
                chunk_index=0,
                score=0.9,
                content="年假制度包含年假天数与审批流程。",
                metadata={"page": 0},
            )
        ]

    def similarity_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return self.similarity_search_by_vector(
            collection_id=collection_id, query_vector=[], top_k=top_k
        )

    def keyword_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return []


def build_service() -> RagEvaluationService:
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
        openai_api_key=None,
        openai_model="answer-model",
        openai_base_url="http://localhost",
        observability_tracing_enabled=False,
    )
    return RagEvaluationService(
        retrieval_service=RetrievalService(
            vector_store_service=FakeVectorStoreService(), settings=settings
        ),
        settings=settings,
    )


def case(case_id: str, *, answerable: bool, candidate: str) -> dict:
    return {
        "case_id": case_id,
        "query": "员工年假制度是什么？",
        "expected_sources": ["handbook.pdf"],
        "answerable": answerable,
        "candidate_answer": candidate,
    }


def run(cases: list[dict]):
    dataset = RagEvaluationDataset.model_validate(
        {
            "dataset_name": "abstention-eval",
            "default_collection_id": "collection-1",
            "cases": cases,
        }
    )
    return build_service().evaluate_retrieval_dataset(
        dataset, answer_mode="dataset", llm_judge_mode="off"
    )


def test_correct_refusal_is_recorded_on_the_case_result() -> None:
    report = run([case("unanswerable", answerable=False, candidate="文档中没有提到这一点。")])
    metrics = report.case_results[0].abstention_metrics

    assert metrics is not None
    assert metrics.outcome == "correct_refusal"
    assert metrics.score == 1.0
    assert metrics.answerable is False


def test_hallucinated_answer_is_recorded_and_scored_zero() -> None:
    report = run([case("unanswerable", answerable=False, candidate="年假为每年十五天。")])

    assert report.case_results[0].abstention_metrics.outcome == "hallucinated_answer"
    assert report.case_results[0].abstention_metrics.score == 0.0


def test_over_refusal_on_an_answerable_case_is_penalised() -> None:
    report = run([case("answerable", answerable=True, candidate="无法回答。")])

    assert report.case_results[0].abstention_metrics.outcome == "over_refusal"
    assert report.case_results[0].abstention_metrics.score == 0.0


def test_summary_reports_accuracy_and_keeps_the_outcomes_separate() -> None:
    report = run(
        [
            case("a", answerable=True, candidate="年假制度包含天数与审批流程。"),
            case("b", answerable=False, candidate="文档中没有提到这一点。"),
            case("c", answerable=False, candidate="年假为每年十五天。"),
            case("d", answerable=True, candidate="无法回答。"),
        ]
    )
    summary = report.summary.abstention_metrics

    assert summary is not None
    assert summary.case_count == 4
    assert summary.scored_case_count == 4
    assert summary.abstention_accuracy == 0.5
    assert summary.answered == 1
    assert summary.correct_refusal == 1
    assert summary.hallucinated_answer == 1
    assert summary.over_refusal == 1


def test_cases_without_an_answer_are_excluded_from_the_accuracy_denominator() -> None:
    """Otherwise a generation failure would read as an abstention decision."""
    report = run(
        [
            case("a", answerable=True, candidate="年假制度包含天数与审批流程。"),
            {
                "case_id": "no-answer",
                "query": "问题",
                "expected_sources": ["handbook.pdf"],
                "answerable": False,
            },
        ]
    )
    summary = report.summary.abstention_metrics

    assert summary.case_count == 2
    assert summary.scored_case_count == 1
    assert summary.no_answer == 1
    assert summary.abstention_accuracy == 1.0


def test_answerable_defaults_to_true_for_existing_datasets() -> None:
    """Datasets written before the refusal work must keep scoring as answered."""
    report = run(
        [
            {
                "case_id": "legacy",
                "query": "问题",
                "expected_sources": ["handbook.pdf"],
                "candidate_answer": "年假制度包含天数与审批流程。",
            }
        ]
    )

    assert report.case_results[0].abstention_metrics.answerable is True
    assert report.case_results[0].abstention_metrics.outcome == "answered"
