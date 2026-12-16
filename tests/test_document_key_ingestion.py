from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.rag.evidence import compute_document_key_from_bytes
from app.rag.splitters import split_documents
from app.services.ingestion_service import IngestionService
from langchain_core.documents import Document


class FakeDocumentRepository:
    def __init__(self, document: dict) -> None:
        self.document = document
        self.touches: list[dict] = []

    def get(self, document_id: str):
        return dict(self.document) if document_id == self.document["id"] else None

    def touch(self, document_id: str, **fields):
        self.touches.append({"document_id": document_id, **fields})
        self.document.update({k: v for k, v in fields.items() if v is not None})
        return dict(self.document)


class CapturingVectorStoreService:
    def __init__(self) -> None:
        self.chunks = []

    def add_documents(self, *, collection_id: str, chunks):
        self.chunks = list(chunks)
        return len(self.chunks)


def build_settings(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        data_dir=tmp_path,
        raw_data_dir=tmp_path / "raw",
        rag_chunk_size=200,
        rag_chunk_overlap=20,
    )


def test_splitter_propagates_document_key_into_every_chunk() -> None:
    documents = [
        Document(page_content="第一页的内容。" * 5, metadata={"page": 0}),
        Document(page_content="第二页的内容。" * 5, metadata={"page": 1}),
    ]

    chunks = split_documents(
        documents,
        collection_id="collection-1",
        document_id="document-1",
        source_name="handbook.pdf",
        source_path="raw/handbook.pdf",
        chunk_size=100,
        chunk_overlap=10,
        document_key="sha256:" + "c" * 64,
    )

    assert chunks
    assert all(chunk.metadata["document_key"] == "sha256:" + "c" * 64 for chunk in chunks)
    # Page metadata from the loader must survive alongside the new key.
    assert {chunk.metadata.get("page") for chunk in chunks} == {0, 1}


def test_splitter_omits_document_key_when_not_supplied() -> None:
    chunks = split_documents(
        [Document(page_content="内容。" * 20, metadata={"page": 3})],
        collection_id="collection-1",
        document_id="document-1",
        source_name="handbook.pdf",
        source_path="raw/handbook.pdf",
        chunk_size=100,
        chunk_overlap=10,
    )

    assert chunks
    assert all("document_key" not in chunk.metadata for chunk in chunks)


def test_ingestion_computes_document_key_from_raw_file_bytes(tmp_path: Path, monkeypatch) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_file = raw_dir / "handbook.txt"
    payload = "员工手册正文内容。".encode("utf-8")
    source_file.write_bytes(payload)

    settings = build_settings(tmp_path)
    repository = FakeDocumentRepository(
        {
            "id": "document-1",
            "collection_id": "collection-1",
            "filename": "handbook.txt",
            "file_path": "raw/handbook.txt",
        }
    )
    vector_store = CapturingVectorStoreService()
    service = IngestionService(
        settings=settings,
        document_repository=repository,
        vector_store_service=vector_store,
    )

    monkeypatch.setattr(
        "app.services.ingestion_service.normalize_document_storage_path",
        lambda file_path, settings: "raw/handbook.txt",
    )
    monkeypatch.setattr(
        "app.services.ingestion_service.resolve_document_storage_path",
        lambda file_path, settings: source_file,
    )
    monkeypatch.setattr(
        "app.services.ingestion_service.load_documents_from_path",
        lambda path: [Document(page_content="员工手册正文内容。", metadata={"page": 0})],
    )

    service.ingest_document("document-1")

    expected_key = compute_document_key_from_bytes(payload)
    assert vector_store.chunks
    assert all(chunk.metadata["document_key"] == expected_key for chunk in vector_store.chunks)


def test_document_key_is_stable_across_reingestion_and_changes_with_content(tmp_path: Path) -> None:
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_bytes(b"same bytes")
    second.write_bytes(b"same bytes")
    third = tmp_path / "c.txt"
    third.write_bytes(b"different bytes")

    assert compute_document_key_from_bytes(first.read_bytes()) == compute_document_key_from_bytes(
        second.read_bytes()
    )
    assert compute_document_key_from_bytes(first.read_bytes()) != compute_document_key_from_bytes(
        third.read_bytes()
    )
