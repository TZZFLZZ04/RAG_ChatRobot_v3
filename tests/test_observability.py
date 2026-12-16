from __future__ import annotations

from types import SimpleNamespace

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.schemas.chat import RetrievedChunk
from app.schemas.rag_eval import RagEvaluationDataset
from app.services.rag_evaluation_service import RagEvaluationService
from app.services.retrieval_service import RetrievalService


class FakeVectorStoreService:
    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2]

    def similarity_search_by_vector(self, **kwargs):
        return [
            RetrievedChunk(
                document_id="doc-1",
                chunk_id="chunk-1",
                source_name="source.txt",
                source_path="data/source.txt",
                chunk_index=0,
                score=0.9,
                content="grounded content",
                metadata={},
            )
        ]

    def keyword_search(self, **kwargs):
        return []


def _run_case(*, tracing_enabled: bool) -> None:
    settings = SimpleNamespace(
        rag_top_k=1,
        rag_score_threshold=0.0,
        rag_use_hybrid_search=True,
        rag_use_rerank=True,
        rag_hybrid_candidate_multiplier=1,
        rag_hybrid_rrf_k=60,
        rag_keyword_score_threshold=0.0,
        rag_max_context_chars=8000,
        rag_eval_llm_max_retries=0,
        rag_eval_llm_retry_base_seconds=0.0,
        openai_api_key=None,
        observability_tracing_enabled=tracing_enabled,
    )
    service = RagEvaluationService(
        RetrievalService(FakeVectorStoreService(), settings),
        settings=settings,
        answer_generator=lambda query, chunks: "grounded answer",
        llm_judge_evaluator=lambda payload: {
            "overall_score": 1.0,
            "groundedness_score": 1.0,
            "relevance_score": 1.0,
            "completeness_score": 1.0,
            "factual_consistency_score": 1.0,
            "strengths": [],
            "weaknesses": [],
            "rationale": "ok",
        },
    )
    dataset = RagEvaluationDataset.model_validate(
        {
            "dataset_name": "trace-eval",
            "default_collection_id": "collection-1",
            "cases": [
                {
                    "case_id": "case-1",
                    "query": "question",
                    "expected_sources": ["source.txt"],
                }
            ],
        }
    )
    service.evaluate_retrieval_case(
        dataset.cases[0],
        dataset=dataset,
        answer_mode="generate",
        llm_judge_mode="require",
    )


def test_rag_custom_span_hierarchy_and_disabled_mode(monkeypatch) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", lambda *args, **kwargs: provider.get_tracer("test"))

    _run_case(tracing_enabled=False)
    assert exporter.get_finished_spans() == ()

    _run_case(tracing_enabled=True)
    spans = exporter.get_finished_spans()
    by_name = {span.name: span for span in spans}
    assert set(by_name) == {
        "rag_request",
        "retrieval",
        "query_embedding",
        "dense_search",
        "keyword_search",
        "rrf_fusion",
        "rerank",
        "context_build",
        "answer_generation",
        "offline_judge",
    }
    root = by_name["rag_request"].context.span_id
    retrieval = by_name["retrieval"].context.span_id
    assert by_name["retrieval"].parent.span_id == root
    for name in ("query_embedding", "dense_search", "keyword_search", "rrf_fusion", "rerank"):
        assert by_name[name].parent.span_id == retrieval
    for name in ("context_build", "answer_generation", "offline_judge"):
        assert by_name[name].parent.span_id == root
