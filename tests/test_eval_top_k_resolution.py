"""Where top_k comes from when a dataset does not pin it.

A dataset that hardcodes default_top_k silently overrides the deployed configuration, so
the evaluation measures a setup nobody runs — the same eval/production divergence as D8.
Datasets should describe *what* to ask; the system configuration decides *how wide* to
retrieve, unless a case deliberately pins it to test that specific width.

Precedence: explicit override > case > dataset > settings.rag_top_k.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


class RecordingVectorStoreService:
    def __init__(self, chunk_count: int = 30) -> None:
        self.requested_top_k: list[int] = []
        self.chunks = [
            RetrievedChunk(
                document_id="doc-1",
                chunk_id=f"doc-1-{index}",
                source_name="handbook.pdf",
                source_path="raw/handbook.pdf",
                chunk_index=index,
                score=1.0 - index / 100,
                content=f"内容{index}。",
                metadata={"page": index},
            )
            for index in range(chunk_count)
        ]

    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def similarity_search_by_vector(self, *, collection_id, query_vector, top_k, score_threshold=0.0):
        self.requested_top_k.append(top_k)
        return list(self.chunks[:top_k])

    def similarity_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        self.requested_top_k.append(top_k)
        return list(self.chunks[:top_k])

    def keyword_search(self, *, collection_id, query, top_k, score_threshold=0.0):
        return []


def build_service(vector_store, *, rag_top_k: int) -> RagEvaluationService:
    settings = SimpleNamespace(
        rag_top_k=rag_top_k,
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
        openai_model="test-model",
        openai_base_url="http://localhost",
        observability_tracing_enabled=False,
    )
    return RagEvaluationService(
        retrieval_service=RetrievalService(vector_store_service=vector_store, settings=settings),
        settings=settings,
    )


def dataset(payload: dict) -> RagEvaluationDataset:
    base = {
        "dataset_name": "top-k-eval",
        "default_collection_id": "collection-1",
        "cases": [
            {
                "case_id": "case-1",
                "query": "问题",
                "expected_sources": ["handbook.pdf"],
            }
        ],
    }
    base.update(payload)
    return RagEvaluationDataset.model_validate(base)


def run(service, ds):
    return service.evaluate_retrieval_dataset(ds, answer_mode="off", llm_judge_mode="off")


def test_dataset_without_default_top_k_uses_the_configured_width() -> None:
    store = RecordingVectorStoreService()
    service = build_service(store, rag_top_k=20)

    report = run(service, dataset({}))

    assert report.summary.top_k == 20
    assert report.case_results[0].top_k == 20
    assert store.requested_top_k[0] == 20


def test_dataset_default_top_k_still_wins_when_explicitly_pinned() -> None:
    store = RecordingVectorStoreService()
    service = build_service(store, rag_top_k=20)

    report = run(service, dataset({"default_top_k": 5}))

    assert report.summary.top_k == 5
    assert store.requested_top_k[0] == 5


def test_case_level_top_k_overrides_the_dataset_default() -> None:
    store = RecordingVectorStoreService()
    service = build_service(store, rag_top_k=20)

    ds = dataset(
        {
            "default_top_k": 5,
            "cases": [
                {
                    "case_id": "case-1",
                    "query": "问题",
                    "expected_sources": ["handbook.pdf"],
                    "top_k": 8,
                }
            ],
        }
    )
    report = run(service, ds)

    assert report.case_results[0].top_k == 8


def test_explicit_override_beats_every_other_source() -> None:
    store = RecordingVectorStoreService()
    service = build_service(store, rag_top_k=20)

    report = service.evaluate_retrieval_dataset(
        dataset({"default_top_k": 5}),
        top_k_override=15,
        answer_mode="off",
        llm_judge_mode="off",
    )

    assert report.summary.top_k == 15
    assert store.requested_top_k[0] == 15


def test_metrics_are_computed_over_the_resolved_width() -> None:
    """A wider width must actually widen the ranked list the metrics see."""
    narrow = build_service(RecordingVectorStoreService(), rag_top_k=5)
    wide = build_service(RecordingVectorStoreService(), rag_top_k=20)

    assert len(run(narrow, dataset({})).case_results[0].retrieved) == 5
    assert len(run(wide, dataset({})).case_results[0].retrieved) == 20
