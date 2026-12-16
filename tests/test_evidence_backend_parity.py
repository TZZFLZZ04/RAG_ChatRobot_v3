"""Evidence matching must mean the same thing on FAISS and Milvus.

Phase-3 acceptance requires identical evidence semantics across backends. Latency is
explicitly *not* comparable between them (proces.md D11), so only the metadata contract
and the resulting match decisions are asserted here.
"""

from __future__ import annotations

from app.rag.evidence import match_evidence_against_chunks
from app.schemas.chat import RetrievedChunk
from app.schemas.common import DocumentChunk
from app.schemas.rag_eval import RagEvidenceLabel

DOCUMENT_KEY = "sha256:" + "e" * 64
EVIDENCE_TEXT = "摘要应简洁地总结研究目标、方法、主要发现和意义，确保摘要清晰、连贯。"


def make_document_chunk() -> DocumentChunk:
    return DocumentChunk(
        document_id="document-1",
        collection_id="collection-1",
        chunk_id="document-1-0",
        chunk_index=0,
        chunk_text=EVIDENCE_TEXT,
        source_name="prompts.pdf",
        source_path="raw/prompts.pdf",
        metadata={"page": 4, "document_key": DOCUMENT_KEY},
    )


def faiss_style_retrieved(chunk: DocumentChunk) -> RetrievedChunk:
    """FAISS stores metadata flattened via ``**chunk.metadata`` and echoes it back."""
    metadata = {
        "document_id": chunk.document_id,
        "collection_id": chunk.collection_id,
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.chunk_index,
        "source_name": chunk.source_name,
        "source_path": chunk.source_path,
        **chunk.metadata,
    }
    return RetrievedChunk(
        document_id=metadata["document_id"],
        chunk_id=metadata["chunk_id"],
        source_name=metadata["source_name"],
        source_path=metadata["source_path"],
        chunk_index=int(metadata["chunk_index"]),
        score=0.9,
        content=chunk.chunk_text,
        metadata=metadata,
    )


def milvus_style_retrieved(chunk: DocumentChunk) -> RetrievedChunk:
    """Milvus round-trips the same dict through the ``metadata_json`` column."""
    metadata_json = dict(chunk.metadata)
    return RetrievedChunk(
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        source_name=chunk.source_name,
        source_path=chunk.source_path,
        chunk_index=chunk.chunk_index,
        score=0.9,
        content=chunk.chunk_text,
        metadata=metadata_json,
    )


def label() -> RagEvidenceLabel:
    return RagEvidenceLabel(
        evidence_id="ev-a",
        document_key=DOCUMENT_KEY,
        source_name="prompts.pdf",
        page_start=5,
        page_end=5,
        text=EVIDENCE_TEXT,
        relevance_grade=2,
    )


def test_both_backends_expose_page_and_document_key_to_the_matcher() -> None:
    chunk = make_document_chunk()

    faiss_metadata = faiss_style_retrieved(chunk).metadata
    milvus_metadata = milvus_style_retrieved(chunk).metadata

    for metadata in (faiss_metadata, milvus_metadata):
        assert metadata["page"] == 4
        assert metadata["document_key"] == DOCUMENT_KEY


def test_evidence_match_decisions_are_identical_across_backends() -> None:
    chunk = make_document_chunk()

    faiss_match = match_evidence_against_chunks(
        labels=[label()], chunks=[faiss_style_retrieved(chunk)]
    )[0]
    milvus_match = match_evidence_against_chunks(
        labels=[label()], chunks=[milvus_style_retrieved(chunk)]
    )[0]

    assert faiss_match.to_dict() == milvus_match.to_dict()
    assert faiss_match.effective_grade == 2
    assert faiss_match.document_match_basis == "document_key"


def test_backend_parity_holds_for_rejection_as_well_as_matching() -> None:
    chunk = make_document_chunk()
    chunk.metadata["page"] = 30  # outside the labelled page range

    faiss_match = match_evidence_against_chunks(
        labels=[label()], chunks=[faiss_style_retrieved(chunk)]
    )[0]
    milvus_match = match_evidence_against_chunks(
        labels=[label()], chunks=[milvus_style_retrieved(chunk)]
    )[0]

    assert faiss_match.to_dict() == milvus_match.to_dict()
    assert faiss_match.matched is False
