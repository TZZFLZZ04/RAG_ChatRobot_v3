from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.core.config import Settings
from app.schemas.common import DocumentChunk
from app.vectorstores.faiss_store import FAISSVectorStoreBackend
from app.vectorstores.milvus_store import MilvusVectorStoreBackend, _MilvusSymbols
import app.vectorstores.faiss_store as faiss_store_module
import app.vectorstores.milvus_store as milvus_store_module


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.1, 0.2]


class FakeFaissStore:
    def __init__(self) -> None:
        self.docstore = SimpleNamespace(_dict={})

    def add_documents(self, documents, ids) -> None:
        for identifier, document in zip(ids, documents):
            self.docstore._dict[identifier] = document

    def save_local(self, path: str) -> None:
        collection_path = Path(path)
        collection_path.mkdir(parents=True, exist_ok=True)
        (collection_path / "index.faiss").touch()
        (collection_path / "index.pkl").touch()

    def delete(self, ids) -> None:
        for identifier in ids:
            self.docstore._dict.pop(identifier, None)


def _chunk(chunk_id: str = "chunk-1") -> DocumentChunk:
    return DocumentChunk(
        document_id="doc-1",
        collection_id="collection-1",
        chunk_id=chunk_id,
        chunk_index=0,
        chunk_text="content",
        source_name="source.txt",
        source_path="data/source.txt",
        metadata={},
    )


def test_faiss_cache_reuses_store_and_invalidates_when_index_mtime_changes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    collection_path = tmp_path / "collection-1"
    collection_path.mkdir()
    index_file = collection_path / "index.faiss"
    pickle_file = collection_path / "index.pkl"
    index_file.write_bytes(b"first")
    pickle_file.write_bytes(b"first")
    stores = [FakeFaissStore(), FakeFaissStore()]
    calls: list[str] = []

    def fake_load(path: str, embeddings, allow_dangerous_deserialization: bool):
        calls.append(path)
        return stores[len(calls) - 1]

    monkeypatch.setattr(faiss_store_module.FAISS, "load_local", fake_load)
    backend = FAISSVectorStoreBackend(tmp_path, FakeEmbeddings())

    assert backend._load_store("collection-1") is stores[0]
    assert backend._load_store("collection-1") is stores[0]
    index_file.write_bytes(b"second-version")
    assert backend._load_store("collection-1") is stores[1]
    assert len(calls) == 2


def test_faiss_write_invalidates_cached_store(tmp_path: Path, monkeypatch) -> None:
    collection_path = tmp_path / "collection-1"
    collection_path.mkdir()
    (collection_path / "index.faiss").touch()
    (collection_path / "index.pkl").touch()
    cached_store = FakeFaissStore()
    reloaded_store = FakeFaissStore()
    calls = 0

    def fake_load(path: str, embeddings, allow_dangerous_deserialization: bool):
        nonlocal calls
        calls += 1
        return cached_store if calls == 1 else reloaded_store

    monkeypatch.setattr(faiss_store_module.FAISS, "load_local", fake_load)
    backend = FAISSVectorStoreBackend(tmp_path, FakeEmbeddings())

    assert backend._load_store("collection-1") is cached_store
    backend.add_documents("collection-1", [_chunk("chunk-2")])
    assert backend._load_store("collection-1") is reloaded_store
    assert calls == 2


def test_faiss_delete_invalidates_cached_store(tmp_path: Path, monkeypatch) -> None:
    collection_path = tmp_path / "collection-1"
    collection_path.mkdir()
    (collection_path / "index.faiss").touch()
    (collection_path / "index.pkl").touch()
    cached_store = FakeFaissStore()
    cached_store.add_documents(
        [
            SimpleNamespace(
                metadata={"document_id": "doc-1"},
                page_content="content",
            )
        ],
        ["chunk-1"],
    )
    reloaded_store = FakeFaissStore()
    calls = 0

    def fake_load(path: str, embeddings, allow_dangerous_deserialization: bool):
        nonlocal calls
        calls += 1
        return cached_store if calls == 1 else reloaded_store

    monkeypatch.setattr(faiss_store_module.FAISS, "load_local", fake_load)
    backend = FAISSVectorStoreBackend(tmp_path, FakeEmbeddings())

    assert backend.delete_by_document_id("collection-1", "doc-1") == 1
    assert backend._load_store("collection-1") is reloaded_store
    assert calls == 2


class FakeConnections:
    def __init__(self) -> None:
        self.connected = False
        self.connect_calls = 0

    def connect(self, **kwargs) -> None:
        self.connected = True
        self.connect_calls += 1

    def has_connection(self, alias: str) -> bool:
        return self.connected


class FakeUtility:
    def __init__(self) -> None:
        self.has_collection_calls = 0

    def has_collection(self, name: str, using: str) -> bool:
        self.has_collection_calls += 1
        return True


class FakeCollection:
    def __init__(self) -> None:
        vector_field = SimpleNamespace(name="embedding", params={"dim": 2})
        self.schema = SimpleNamespace(fields=[vector_field])
        self.load_calls = 0

    def load(self) -> None:
        self.load_calls += 1


def test_milvus_connection_collection_and_load_are_reused_and_dead_connection_rebuilds(
    monkeypatch,
) -> None:
    connections = FakeConnections()
    utility = FakeUtility()
    collection = FakeCollection()
    symbols = _MilvusSymbols(
        Collection=lambda *args, **kwargs: collection,
        CollectionSchema=object,
        DataType=SimpleNamespace(),
        FieldSchema=object,
        connections=connections,
        utility=utility,
    )
    backend = MilvusVectorStoreBackend(Settings(vector_backend="milvus"), FakeEmbeddings())
    backend._symbols = symbols

    assert backend._ensure_collection(2) is collection
    assert backend._ensure_collection(2) is collection
    assert connections.connect_calls == 1
    assert utility.has_collection_calls == 1
    assert collection.load_calls == 1

    connections.connected = False
    assert backend._ensure_collection(2) is collection
    assert connections.connect_calls == 2
    assert utility.has_collection_calls == 2
    assert collection.load_calls == 2

    original_pid = backend._pid
    connections.connected = True
    monkeypatch.setattr(milvus_store_module.os, "getpid", lambda: original_pid + 1)
    assert backend._ensure_collection(2) is collection
    assert connections.connect_calls == 3
    assert utility.has_collection_calls == 3
    assert collection.load_calls == 3
