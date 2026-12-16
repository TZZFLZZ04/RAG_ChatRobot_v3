from __future__ import annotations

import json

import pytest

from app.core.config import Settings
from app.schemas.chat import RetrievedChunk
from scripts.embedding_replay import experiment


class Backend:
    def __init__(self):
        self.vectors = []

    def similarity_search_by_vector(self, *, query_vector, **kwargs):
        self.vectors.append(query_vector)
        return [self.chunk(i) for i in ([0, 1] if query_vector[0] > 0 else [1, 0])]

    def keyword_search(self, **kwargs):
        return [self.chunk(0), self.chunk(1)]

    def chunk(self, i):
        return RetrievedChunk(chunk_id=f"secret-{i}", document_id="doc", source_name="name",
                              source_path="p", content="private passage", chunk_index=i, score=0.8)


def test_request_cap_and_unchanged_vector_replays():
    calls = []
    backend = Backend()

    def embed(q):
        calls.append(q)
        return [1.0 if len(calls) % 2 else -1.0, 0.25]

    questions = {str(i): f"private question {i}" for i in range(4)}
    output = experiment(questions, embed, backend, Settings(_env_file=None), "collection", 2)
    assert len(calls) == 12 and len(backend.vectors) == 60
    assert all(calls.count(q) == 3 for q in questions.values())
    for i in range(0, 60, 5):
        assert all(v is backend.vectors[i] for v in backend.vectors[i:i+5])
    assert output[0]["pairs"][0]["dense"]["order_changed"]
    assert output[0]["vectors"][0]["stable"]
    assert "secret" not in json.dumps(output) and "private" not in json.dumps(output)
    with pytest.raises(ValueError):
        experiment(dict(questions, extra="extra"), embed, backend, Settings(_env_file=None), "collection", 2)
    assert len(calls) == 12


def test_embedding_error_never_retries():
    calls = []

    def embed(q):
        calls.append(q)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        experiment({str(i): str(i) for i in range(4)}, embed, Backend(), Settings(_env_file=None), "c", 2)
    assert len(calls) == 1


def test_same_vector_score_drift_is_reported():
    class DriftingBackend(Backend):
        def similarity_search_by_vector(self, **kwargs):
            chunks = super().similarity_search_by_vector(**kwargs)
            chunks[-1].score += len(self.vectors) * 1e-10
            return chunks

    result = experiment({str(i): str(i) for i in range(4)}, lambda _: [1., 0.],
                        DriftingBackend(), Settings(_env_file=None), "c", 2)
    for item in result:
        assert all(not v["stable"] and len(v["differing_replays"]) == 4 for v in item["vectors"])
        assert all(p["cosine_distance"] == p["max_abs"] == 0 for p in item["pairs"])
