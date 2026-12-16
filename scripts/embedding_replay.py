"""Read-only retrieval experiment. Callers supply an authorized single-request embedder."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from itertools import combinations
import math
from struct import pack

from app.core.config import Settings
from app.schemas.chat import RetrievedChunk
from app.services.retrieval_service import RetrievalService
from app.vectorstores.milvus_store import MilvusVectorStoreBackend
from scripts.retrieval_diagnostics import _tag


class _ReplayStore:
    """Capture both channels while running the production fusion and reranker."""

    def __init__(self, backend: MilvusVectorStoreBackend, vector: list[float]):
        self.backend = backend
        self.vector = vector

    def embed_query(self, query: str) -> list[float]:
        return self.vector

    def similarity_search_by_vector(self, **kwargs) -> list[RetrievedChunk]:
        self.dense = self.backend.similarity_search_by_vector(**kwargs)
        if not self.dense:
            raise ValueError("Empty dense result.")
        return self.dense

    def keyword_search(self, **kwargs) -> list[RetrievedChunk]:
        self.keyword = self.backend.keyword_search(**kwargs)
        return self.keyword


def _ranked(chunks: list[RetrievedChunk]) -> list[tuple[str, float]]:
    return [(_tag(c.chunk_id), c.score) for c in chunks]


def _compare(a: list[tuple], b: list[tuple]) -> dict:
    left, right = dict(a), dict(b)
    if len(left) != len(a) or len(right) != len(b):
        raise ValueError("Duplicate chunk identity.")
    return dict(set_changed=left.keys() != right.keys(), order_changed=list(left) != list(right),
                scores_changed=sum(left[k] != right[k] for k in left.keys() & right.keys()))


def _replay(query: str, vector: list[float], backend: MilvusVectorStoreBackend,
            settings: Settings, collection: str) -> dict:
    store = _ReplayStore(backend, vector)
    service = RetrievalService(store, settings)
    runs = []
    for _ in range(5):
        final = service.retrieve(query=query, collection_id=collection, top_k=settings.rag_top_k,
                                 use_hybrid_search=True, use_rerank=True)
        runs.append(dict(dense=_ranked(store.dense), keyword=_ranked(store.keyword),
                         final=_ranked(final),
                         hybrid=[(_tag(x.chunk_id), x.metadata.get("hybrid_score")) for x in final]))
    dense = runs[0]["dense"]
    gaps = {str(n): dense[n-1][1] - dense[n][1] for n in {settings.rag_top_k, len(dense)-1}
            if 0 < n < len(dense)}
    # Milvus FLOAT_VECTOR uses single-precision coordinates.
    digest = sha256(pack(f"<{len(vector)}f", *vector)).hexdigest()
    return dict(float32_sha256=digest, stable=all(run == runs[0] for run in runs),
                dense_gaps_after_rank=gaps, first=runs[0],
                differing_replays=[dict(replay=i, result=r) for i, r in enumerate(runs, 1) if r != runs[0]])


def experiment(questions: dict[str, str], embed: Callable[[str], list[float]],
               backend: MilvusVectorStoreBackend, settings: Settings, collection: str,
               dimension: int) -> list[dict]:
    if len(questions) != 4 or len(set(questions.values())) != 4:
        raise ValueError("Expected exactly four distinct authorized queries.")
    output = []
    for key, query in questions.items():
        vectors, results, pairs = [], [], []
        for _ in range(3):
            vector = embed(query)
            if len(vector) != dimension or not all(map(math.isfinite, vector)) or not math.hypot(*vector):
                raise ValueError("Invalid embedding.")
            vectors.append(vector)
            results.append(_replay(query, vector, backend, settings, collection))
        for i, j in combinations(range(3), 2):
            x, y = vectors[i], vectors[j]
            nx, ny = math.hypot(*x), math.hypot(*y)
            # Half squared distance between unit vectors avoids cancellation near cosine 1.
            distance = math.fsum((a/nx - b/ny)**2 for a, b in zip(x, y)) / 2
            first, second = results[i]["first"], results[j]["first"]
            pairs.append(dict(requests=[i+1, j+1], cosine_distance=distance,
                              max_abs=max(abs(a-b) for a, b in zip(x, y)),
                              **{k: _compare(first[k], second[k]) for k in first}))
        output.append(dict(case=_tag(key), vectors=results, pairs=pairs))
    return output
