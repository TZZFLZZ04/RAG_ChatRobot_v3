"""Graded relevance behaviour: grade 1 must inform ranking without breaking sufficiency.

Grade 2 means "sufficient evidence"; grade 1 means "partially relevant, not sufficient
alone" (proces.md §4.2). Sufficiency asks whether the *necessary* evidence was retrieved,
so grade-1 spans must contribute to recall, precision and nDCG while staying out of the
sufficiency denominator — otherwise labelling any partial evidence would permanently
zero the metric.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService

DOCUMENT_KEY = "sha256:" + "f" * 64
NECESSARY = "摘要应简洁地总结研究目标、方法、主要发现和意义，确保摘要清晰、连贯。"
PARTIAL = "学术润色涉及对论文草稿的语言、语法、逻辑和结构进行改进，以提高其清晰度。"


class FakeVectorStoreService:
    def __init__(self, dense_results) -> None:
        self.dense_results = dense_results

    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def similarity_search_by_vector(self, *, collection_id, query_vector, top_k, score_threshold=0.0):
        return list(self.dense_results)

    def similarity_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return list(self.dense_results)

    def keyword_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return []


def make_chunk(chunk_id: str, content: str, *, page: int) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="document-1",
        chunk_id=chunk_id,
        source_name="prompts.pdf",
        source_path="raw/prompts.pdf",
        chunk_index=0,
        score=0.9,
        content=content,
        metadata={"page": page, "document_key": DOCUMENT_KEY},
    )


def build_service(chunks) -> RagEvaluationService:
    settings = SimpleNamespace(
        rag_top_k=5,
        rag_score_threshold=0.0,
        rag_use_hybrid_search=False,
        rag_use_rerank=False,
        rag_hybrid_candidate_multiplier=3,
        rag_hybrid_rrf_k=60,
        rag_keyword_score_threshold=0.2,
        rag_max_context_chars=8000,
        rag_eval_llm_judge_model=None,
        rag_eval_llm_max_retries=0,
        rag_eval_llm_retry_base_seconds=0.0,
        openai_api_key=None,
        openai_model="test-model",
        openai_base_url="http://localhost",
        observability_tracing_enabled=False,
    )
    return RagEvaluationService(
        retrieval_service=RetrievalService(
            vector_store_service=FakeVectorStoreService(chunks), settings=settings
        ),
        settings=settings,
    )


def label(evidence_id: str, text: str, *, page: int, grade: int) -> dict:
    return {
        "evidence_id": evidence_id,
        "document_key": DOCUMENT_KEY,
        "source_name": "prompts.pdf",
        "page_start": page,
        "page_end": page,
        "text": text,
        "relevance_grade": grade,
    }


def dataset(evidence: list[dict]) -> RagEvaluationDataset:
    return RagEvaluationDataset.model_validate(
        {
            "dataset_name": "graded-eval",
            "default_collection_id": "collection-1",
            "default_top_k": 5,
            "cases": [
                {
                    "case_id": "graded-case",
                    "query": "文档建议摘要概括哪些内容？",
                    "expected_sources": ["prompts.pdf"],
                    "relevant_evidence": evidence,
                }
            ],
        }
    )


def run(service: RagEvaluationService, ds: RagEvaluationDataset):
    return service.evaluate_retrieval_dataset(
        ds, answer_mode="off", llm_judge_mode="off"
    ).case_results[0].evidence_metrics


def test_sufficiency_ignores_grade_one_spans_in_its_denominator() -> None:
    """Retrieving all necessary evidence is sufficient even if partial spans are missed."""
    service = build_service([make_chunk("c0", NECESSARY, page=4)])
    metrics = run(
        service,
        dataset(
            [
                label("necessary", NECESSARY, page=5, grade=2),
                label("partial", PARTIAL, page=6, grade=1),
            ]
        ),
    )

    assert metrics.retrieval_sufficiency == 1.0
    assert metrics.necessary_evidence_count == 1
    assert metrics.sufficient_evidence_count == 1
    # Recall still spans every label, so the missed partial span is visible.
    assert metrics.total_evidence_count == 2
    assert metrics.evidence_recall_at_k == 0.5


def test_sufficiency_is_zero_when_a_necessary_span_is_missing() -> None:
    # Chunk pages are 0-based (loader metadata); label pages are 1-based.
    service = build_service([make_chunk("c0", PARTIAL, page=5)])
    metrics = run(
        service,
        dataset(
            [
                label("necessary", NECESSARY, page=5, grade=2),
                label("partial", PARTIAL, page=6, grade=1),
            ]
        ),
    )

    assert metrics.retrieval_sufficiency == 0.0
    assert metrics.evidence_recall_at_k == 0.5


def test_case_with_only_grade_one_labels_reports_sufficiency_as_unmeasurable() -> None:
    """No necessary evidence means sufficiency has no denominator; it must not read 1.0."""
    service = build_service([make_chunk("c0", PARTIAL, page=5)])
    metrics = run(service, dataset([label("partial", PARTIAL, page=6, grade=1)]))

    assert metrics.necessary_evidence_count == 0
    assert metrics.retrieval_sufficiency is None
    assert metrics.evidence_recall_at_k == 1.0


def test_grade_one_span_is_capped_at_one_even_when_fully_covered() -> None:
    service = build_service([make_chunk("c0", PARTIAL, page=5)])
    metrics = run(service, dataset([label("partial", PARTIAL, page=6, grade=1)]))

    assert metrics.matches[0].effective_grade == 1
    assert metrics.matches[0].coverage_ratio == 1.0


def test_grade_one_spans_contribute_to_precision() -> None:
    """A partially relevant chunk is not noise; counting it as such understates precision."""
    chunks = [make_chunk("c0", NECESSARY, page=4), make_chunk("c1", PARTIAL, page=5)]
    with_partial = run(
        build_service(chunks),
        dataset(
            [
                label("necessary", NECESSARY, page=5, grade=2),
                label("partial", PARTIAL, page=6, grade=1),
            ]
        ),
    )
    without_partial = run(
        build_service(chunks),
        dataset([label("necessary", NECESSARY, page=5, grade=2)]),
    )

    assert with_partial.evidence_precision_at_k > without_partial.evidence_precision_at_k


def test_graded_ndcg_prefers_grade_two_above_grade_one() -> None:
    ds = dataset(
        [
            label("necessary", NECESSARY, page=5, grade=2),
            label("partial", PARTIAL, page=6, grade=1),
        ]
    )
    better = run(
        build_service([make_chunk("c0", NECESSARY, page=4), make_chunk("c1", PARTIAL, page=5)]),
        ds,
    )
    worse = run(
        build_service([make_chunk("c1", PARTIAL, page=5), make_chunk("c0", NECESSARY, page=4)]),
        ds,
    )

    assert better.evidence_ndcg_at_k > worse.evidence_ndcg_at_k


def test_summary_sufficiency_averages_only_measurable_cases() -> None:
    service = build_service([make_chunk("c0", NECESSARY, page=4)])
    ds = RagEvaluationDataset.model_validate(
        {
            "dataset_name": "graded-eval",
            "default_collection_id": "collection-1",
            "default_top_k": 5,
            "cases": [
                {
                    "case_id": "has-necessary",
                    "query": "问题一",
                    "expected_sources": ["prompts.pdf"],
                    "relevant_evidence": [label("n1", NECESSARY, page=5, grade=2)],
                },
                {
                    "case_id": "partial-only",
                    "query": "问题二",
                    "expected_sources": ["prompts.pdf"],
                    "relevant_evidence": [label("p1", PARTIAL, page=6, grade=1)],
                },
            ],
        }
    )

    summary = service.evaluate_retrieval_dataset(
        ds, answer_mode="off", llm_judge_mode="off"
    ).summary.evidence_metrics

    # Only the case that has necessary evidence counts toward sufficiency.
    assert summary.retrieval_sufficiency == 1.0
    assert summary.sufficiency_case_count == 1
    assert summary.case_count == 2
