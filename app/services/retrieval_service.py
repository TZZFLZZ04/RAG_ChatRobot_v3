from __future__ import annotations

from time import perf_counter

from app.core.config import Settings
from app.core.tracing import traced_span
from app.rag.retrieval import reciprocal_rank_fuse, rerank_chunk_score
from app.schemas.chat import RetrievedChunk
from app.services.vector_store_service import VectorStoreService


class RetrievalService:
    def __init__(self, vector_store_service: VectorStoreService, settings: Settings):
        self.vector_store_service = vector_store_service
        self.settings = settings

    def _dense_candidate_limit(self, top_k: int) -> int:
        return max(top_k, top_k * max(self.settings.rag_hybrid_candidate_multiplier, 1))

    def _keyword_candidate_limit(self, top_k: int) -> int:
        return max(top_k, top_k * max(self.settings.rag_hybrid_candidate_multiplier, 1))

    def _use_hybrid_search(self, use_hybrid_search: bool | None) -> bool:
        if use_hybrid_search is None:
            return self.settings.rag_use_hybrid_search
        return use_hybrid_search

    def _use_rerank(self, use_rerank: bool | None) -> bool:
        if use_rerank is None:
            return self.settings.rag_use_rerank
        return use_rerank

    def _dense_search(
        self,
        *,
        query_vector: list[float],
        collection_id: str,
        top_k: int,
        score_threshold: float,
    ) -> list[RetrievedChunk]:
        return self.vector_store_service.similarity_search_by_vector(
            collection_id=collection_id,
            query_vector=query_vector,
            top_k=self._dense_candidate_limit(top_k),
            score_threshold=score_threshold,
        )

    def _keyword_search(
        self,
        *,
        query: str,
        collection_id: str,
        top_k: int,
    ) -> list[RetrievedChunk]:
        return self.vector_store_service.keyword_search(
            collection_id=collection_id,
            query=query,
            top_k=self._keyword_candidate_limit(top_k),
            score_threshold=self.settings.rag_keyword_score_threshold,
        )

    def _hybrid_search(
        self,
        *,
        query: str,
        collection_id: str,
        top_k: int,
        score_threshold: float,
    ) -> list[RetrievedChunk]:
        query_vector = self.vector_store_service.embed_query(query)
        dense_results = self._dense_search(
            query_vector=query_vector,
            collection_id=collection_id,
            top_k=top_k,
            score_threshold=score_threshold,
        )
        keyword_results = self._keyword_search(
            query=query,
            collection_id=collection_id,
            top_k=top_k,
        )
        if not keyword_results:
            return dense_results[:top_k]
        if not dense_results:
            return keyword_results[:top_k]
        return reciprocal_rank_fuse(
            [
                ("dense", dense_results),
                ("keyword", keyword_results),
            ],
            rrf_k=self.settings.rag_hybrid_rrf_k,
        )[: self._dense_candidate_limit(top_k)]

    def _rerank(self, *, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        reranked = [chunk.model_copy(deep=True) for chunk in chunks]
        for chunk in reranked:
            chunk.metadata = dict(chunk.metadata or {})
            chunk.metadata["pre_rerank_score"] = float(chunk.score or 0.0)
            chunk.score = rerank_chunk_score(query, chunk)
            chunk.metadata["rerank_score"] = float(chunk.score or 0.0)

        reranked.sort(
            key=lambda item: (
                float(item.score or 0.0),
                float(item.metadata.get("pre_rerank_score", 0.0)),
            ),
            reverse=True,
        )
        return reranked[:top_k]

    def retrieve(
        self,
        *,
        query: str,
        collection_id: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        use_hybrid_search: bool | None = None,
        use_rerank: bool | None = None,
    ) -> list[RetrievedChunk]:
        chunks, _ = self.retrieve_with_timings(
            query=query,
            collection_id=collection_id,
            top_k=top_k,
            score_threshold=score_threshold,
            use_hybrid_search=use_hybrid_search,
            use_rerank=use_rerank,
        )
        return chunks

    def retrieve_with_timings(
        self,
        *,
        query: str,
        collection_id: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        use_hybrid_search: bool | None = None,
        use_rerank: bool | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        effective_top_k = top_k or self.settings.rag_top_k
        effective_score_threshold = (
            self.settings.rag_score_threshold
            if score_threshold is None
            else score_threshold
        )

        timings = {
            "query_embedding_ms": 0.0,
            "dense_search_ms": 0.0,
            "keyword_search_ms": 0.0,
            "fusion_ms": 0.0,
            "rerank_ms": 0.0,
        }
        tracing_enabled = bool(
            getattr(self.settings, "observability_tracing_enabled", False)
        )

        with traced_span("retrieval", enabled=tracing_enabled):
            started_at = perf_counter()
            with traced_span("query_embedding", enabled=tracing_enabled):
                query_vector = self.vector_store_service.embed_query(query)
            timings["query_embedding_ms"] = (perf_counter() - started_at) * 1000

            started_at = perf_counter()
            with traced_span("dense_search", enabled=tracing_enabled):
                dense_results = self._dense_search(
                    query_vector=query_vector,
                    collection_id=collection_id,
                    top_k=effective_top_k,
                    score_threshold=effective_score_threshold,
                )
            timings["dense_search_ms"] = (perf_counter() - started_at) * 1000

            if self._use_hybrid_search(use_hybrid_search):
                started_at = perf_counter()
                with traced_span("keyword_search", enabled=tracing_enabled):
                    keyword_results = self._keyword_search(
                        query=query,
                        collection_id=collection_id,
                        top_k=effective_top_k,
                    )
                timings["keyword_search_ms"] = (perf_counter() - started_at) * 1000

                started_at = perf_counter()
                with traced_span("rrf_fusion", enabled=tracing_enabled):
                    if not keyword_results:
                        candidates = dense_results[:effective_top_k]
                    elif not dense_results:
                        candidates = keyword_results[:effective_top_k]
                    else:
                        candidates = reciprocal_rank_fuse(
                            [
                                ("dense", dense_results),
                                ("keyword", keyword_results),
                            ],
                            rrf_k=self.settings.rag_hybrid_rrf_k,
                        )[: self._dense_candidate_limit(effective_top_k)]
                timings["fusion_ms"] = (perf_counter() - started_at) * 1000
            else:
                candidates = dense_results

            if self._use_rerank(use_rerank):
                started_at = perf_counter()
                with traced_span("rerank", enabled=tracing_enabled):
                    results = self._rerank(
                        query=query,
                        chunks=candidates,
                        top_k=effective_top_k,
                    )
                timings["rerank_ms"] = (perf_counter() - started_at) * 1000
            else:
                results = candidates[:effective_top_k]

        return results, timings
