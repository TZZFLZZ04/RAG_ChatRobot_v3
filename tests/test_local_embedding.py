from __future__ import annotations

import math
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.services.embedding_service import EmbeddingService


def local(**kwargs):
    options = dict(embedding_provider="local", milvus_collection="chatrobot_documents_qwen3_local_1024",
                   vector_backend="milvus", openai_api_key=None)
    return Settings(_env_file=None, **dict(options, **kwargs))


def test_local_selection_without_cloud_key(monkeypatch):
    from app.services.local_embedding import LocalEmbeddings
    monkeypatch.setattr("app.services.embedding_service.OpenAIEmbeddings", lambda **kw: pytest.fail("cloud"))
    s = local(openai_model="unchanged-chat")
    assert isinstance(EmbeddingService(s).get_embeddings(), LocalEmbeddings)
    assert s.openai_model == "unchanged-chat"
    assert Settings(_env_file=None).embedding_provider == "cloud"


@pytest.mark.parametrize("options", [
    dict(milvus_collection="chatrobot_documents_qwen3_4096"), dict(embedding_provider="cloud"),
    dict(local_embedding_base_url="https://example.org"), dict(local_embedding_dimension=4096),
    dict(local_embedding_revision="main"), dict(vector_backend="faiss"), dict(embedding_provider="typo"),
])
def test_reject_unsafe_selection(options):
    with pytest.raises(ValueError):
        local(**options)


def test_query_template_and_document_separation():
    from scripts.local_embedding_server import format_inputs
    assert format_inputs("query", ["q"])[0].endswith("\nQuery:q")
    assert format_inputs("document", ["d"]) == ["d"]
    with pytest.raises(ValueError):
        format_inputs("query", ["a", "b"])


@pytest.mark.parametrize("vector", [[1.], [0.]*1024, [2.]*1024, [math.inf]*1024, [math.nan]*1024])
def test_invalid_vectors(vector):
    from app.services.local_embedding import check_vectors
    with pytest.raises(ValueError):
        check_vectors([vector], 1)


@pytest.mark.parametrize("error,code", [(httpx.ConnectError, "LOCAL_UNAVAILABLE"),
                                        (httpx.ReadTimeout, "LOCAL_TIMEOUT")])
def test_no_paid_fallback(error, code):
    from app.services.local_embedding import LocalEmbeddings
    def handler(request):
        assert request.url.host == "127.0.0.1"
        assert "authorization" not in request.headers
        raise error("offline")

    client = LocalEmbeddings(local(openai_api_key="unused"), transport=httpx.MockTransport(handler))
    with pytest.raises(ServiceUnavailableError) as exc:
        client.embed_query("q")
    assert exc.value.code == code


def test_wrong_identity_fails_before_text():
    from app.services.local_embedding import LocalEmbeddings
    def handler(request):
        assert request.url.path == "/health"
        return httpx.Response(200, json={"identity": {"revision": "bad"}})
    with pytest.raises(ServiceUnavailableError, match="identity"):
        LocalEmbeddings(local(), transport=httpx.MockTransport(handler)).embed_query("q")


def test_gpu_unavailable():
    from scripts.local_embedding_server import require_device
    with pytest.raises(RuntimeError, match="CUDA_UNAVAILABLE"):
        require_device("cuda", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))


@pytest.mark.parametrize("code", ["CUDA_UNAVAILABLE", "LOCAL_OOM", "MODEL_LOAD_FAILED"])
def test_health_load_failure(code):
    from scripts.local_embedding_server import create_app
    client = TestClient(create_app(None, code))
    assert client.get("/health").status_code == 503
    assert client.get("/health").json()["code"] == code


def test_local_identity_bound_to_space_and_snapshot():
    from app.rag.run_identity import release_config
    from app.rag.regression_gate import check_comparability
    s = local(embedding_index_sha256="a"*64, openai_api_key="do-not-print")
    cfg = release_config(s, dataset_path="data.json", collection_id="c")
    assert cfg["measurement_mode"] == "end_to_end"
    identity = cfg["embedding_identity"]
    assert identity["revision"] == s.local_embedding_revision
    assert identity["dimension"] == 1024 and identity["index_sha256"] == "a"*64
    assert cfg["embedding_model"] == s.local_embedding_model and "do-not-print" not in str(cfg)
    for key in ("revision", "dtype", "endpoint_sha256", "index_sha256", "provider", "template"):
        other = dict(cfg, embedding_identity=dict(identity, **{key: "other"}))
        assert any(d["key"] == "embedding_identity" for d in
                   check_comparability(baseline_config=cfg, candidate_config=other))


def test_local_release_requires_snapshot():
    from app.rag.run_identity import release_config
    with pytest.raises(ValueError, match="snapshot"):
        release_config(local(), dataset_path="data.json", collection_id="c")


def test_model_collection_description_required():
    from app.vectorstores.milvus_store import MilvusVectorStoreBackend
    backend = MilvusVectorStoreBackend(local(), None)
    with pytest.raises(ValueError, match="identity"):
        backend.check_space(SimpleNamespace(description="old"), 1024)
    with pytest.raises(ServiceUnavailableError):
        backend.check_space(SimpleNamespace(description="old"), 4096)
