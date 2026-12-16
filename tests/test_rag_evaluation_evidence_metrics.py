from __future__ import annotations

from types import SimpleNamespace

from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService

DOCUMENT_KEY = "sha256:" + "d" * 64

EVIDENCE_A = "摘要应简洁地总结研究目标、方法、主要发现和意义，确保摘要清晰、连贯。"
EVIDENCE_B = "标题应该是简洁、明确和有信息量的，避免使用研究、调查、发展或观察等词语。"


class FakeVectorStoreService:
    def __init__(self, *, dense_results=None) -> None:
        self.dense_results = dense_results or []

    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def similarity_search_by_vector(self, *, collection_id, query_vector, top_k, score_threshold=0.0):
        return list(self.dense_results)

    def similarity_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return list(self.dense_results)

    def keyword_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return []


def make_chunk(chunk_id: str, content: str, *, page: int, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="document-1",
        chunk_id=chunk_id,
        source_name="prompts.pdf",
        source_path="raw/prompts.pdf",
        chunk_index=0,
        score=score,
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
    vector_store = FakeVectorStoreService(dense_results=chunks)
    retrieval_service = RetrievalService(vector_store_service=vector_store, settings=settings)
    return RagEvaluationService(retrieval_service=retrieval_service, settings=settings)


def build_dataset(evidence: list[dict]) -> RagEvaluationDataset:
    return RagEvaluationDataset.model_validate(
        {
            "dataset_name": "evidence-eval",
            "default_collection_id": "collection-1",
            "default_top_k": 5,
            "cases": [
                {
                    "case_id": "abstract-components",
                    "query": "文档建议研究论文摘要概括哪些核心内容？",
                    "expected_sources": ["prompts.pdf"],
                    "relevant_evidence": evidence,
                }
            ],
        }
    )


def evidence_label(evidence_id: str, text: str, *, page: int, grade: int = 2) -> dict:
    return {
        "evidence_id": evidence_id,
        "document_key": DOCUMENT_KEY,
        "source_name": "prompts.pdf",
        "page_start": page,
        "page_end": page,
        "text": text,
        "relevance_grade": grade,
    }


def test_evidence_labels_become_the_primary_metric_level() -> None:
    service = build_service([make_chunk("c0", EVIDENCE_A, page=4)])
    dataset = build_dataset([evidence_label("ev-a", EVIDENCE_A, page=5)])

    report = service.evaluate_retrieval_dataset(dataset, answer_mode="off", llm_judge_mode="off")
    case = report.case_results[0]

    assert case.primary_label_level == "evidence"
    assert case.primary_metrics is not None
    assert case.evidence_metrics is not None
    assert case.evidence_metrics.evidence_recall_at_k == 1.0
    assert case.evidence_metrics.retrieval_sufficiency == 1.0
    assert report.summary.primary_label_level == "evidence"
    assert report.summary.evidence_metrics is not None


def test_evidence_recall_reflects_partially_retrieved_evidence_set() -> None:
    service = build_service([make_chunk("c0", EVIDENCE_A, page=4)])
    dataset = build_dataset(
        [
            evidence_label("ev-a", EVIDENCE_A, page=5),
            evidence_label("ev-b", EVIDENCE_B, page=4),
        ]
    )

    report = service.evaluate_retrieval_dataset(dataset, answer_mode="off", llm_judge_mode="off")
    metrics = report.case_results[0].evidence_metrics

    assert metrics.total_evidence_count == 2
    assert metrics.matched_evidence_count == 1
    assert metrics.evidence_recall_at_k == 0.5
    # One of two required spans is missing, so Top-K is not sufficient to answer fully.
    assert metrics.retrieval_sufficiency == 0.0


def test_evidence_metrics_survive_a_different_chunk_boundary() -> None:
    """The same labels must score identically when the splitter changes."""
    coarse = build_service([make_chunk("coarse-0", EVIDENCE_A + "补充说明。", page=4)])
    fine = build_service(
        [
            make_chunk("fine-0", "摘要应简洁地总结研究目标、方法、", page=4),
            make_chunk("fine-1", "主要发现和意义，确保摘要清晰、连贯。", page=4),
        ]
    )
    dataset = build_dataset([evidence_label("ev-a", EVIDENCE_A, page=5)])

    coarse_metrics = coarse.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0].evidence_metrics
    fine_metrics = fine.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0].evidence_metrics

    assert coarse_metrics.evidence_recall_at_k == fine_metrics.evidence_recall_at_k == 1.0
    assert coarse_metrics.retrieval_sufficiency == fine_metrics.retrieval_sufficiency == 1.0


def test_evidence_precision_penalises_irrelevant_top_k_results() -> None:
    service = build_service(
        [
            make_chunk("c0", EVIDENCE_A, page=4),
            make_chunk("noise-1", "本节讲解如何撰写投稿信。", page=4),
            make_chunk("noise-2", "本节讲解审稿人反馈处理。", page=4),
        ]
    )
    dataset = build_dataset([evidence_label("ev-a", EVIDENCE_A, page=5)])

    metrics = service.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0].evidence_metrics

    assert metrics.evidence_precision_at_k < 1.0
    assert metrics.evidence_mrr_at_k == 1.0


def test_evidence_mrr_reflects_rank_of_first_sufficient_evidence() -> None:
    service = build_service(
        [
            make_chunk("noise-1", "完全无关的内容。", page=4),
            make_chunk("c1", EVIDENCE_A, page=4),
        ]
    )
    dataset = build_dataset([evidence_label("ev-a", EVIDENCE_A, page=5)])

    metrics = service.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0].evidence_metrics

    assert metrics.evidence_mrr_at_k == 0.5


def test_graded_ndcg_ranks_sufficient_evidence_above_partial_evidence() -> None:
    grade_two_first = build_service(
        [
            make_chunk("full", EVIDENCE_A, page=4),
            make_chunk("partial", "标题应该是简洁、明确和有信息量的，", page=3),
        ]
    )
    partial_first = build_service(
        [
            make_chunk("partial", "标题应该是简洁、明确和有信息量的，", page=3),
            make_chunk("full", EVIDENCE_A, page=4),
        ]
    )
    dataset = build_dataset(
        [
            evidence_label("ev-a", EVIDENCE_A, page=5),
            evidence_label("ev-b", EVIDENCE_B, page=4),
        ]
    )

    better = grade_two_first.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0].evidence_metrics
    worse = partial_first.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0].evidence_metrics

    assert better.evidence_ndcg_at_k >= worse.evidence_ndcg_at_k


def test_evidence_match_records_are_written_into_the_case_result() -> None:
    service = build_service([make_chunk("c0", EVIDENCE_A, page=4)])
    dataset = build_dataset([evidence_label("ev-a", EVIDENCE_A, page=5)])

    case = service.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0]

    assert case.relevant_evidence_ids == ["ev-a"]
    match = case.evidence_metrics.matches[0]
    assert match.evidence_id == "ev-a"
    assert match.matched is True
    assert match.document_match_basis == "document_key"
    assert match.matched_chunk_ids == ["c0"]


def test_source_only_case_still_reports_source_only_when_no_evidence_labels() -> None:
    service = build_service([make_chunk("c0", EVIDENCE_A, page=4)])
    dataset = RagEvaluationDataset.model_validate(
        {
            "dataset_name": "source-only-eval",
            "default_collection_id": "collection-1",
            "cases": [
                {
                    "case_id": "no-evidence",
                    "query": "问题",
                    "expected_sources": ["prompts.pdf"],
                }
            ],
        }
    )

    case = service.evaluate_retrieval_dataset(
        dataset, answer_mode="off", llm_judge_mode="off"
    ).case_results[0]

    assert case.primary_label_level == "source-only"
    assert case.primary_metrics is None
    assert case.evidence_metrics is None
