from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.schemas.common import DocumentChunk


RECURSIVE_TEXT_SEPARATORS: list[str] = [
    "\r\n\r\n",
    "\n\n",
    "\r\n",
    "\n",
    "。",
    "！",
    "？",
    ". ",
    "! ",
    "? ",
    "；",
    "; ",
    "，",
    ", ",
    " ",
    "",
]


def build_text_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=RECURSIVE_TEXT_SEPARATORS,
        keep_separator="end",
    )


def split_documents(
    documents: list[Document],
    *,
    collection_id: str,
    document_id: str,
    source_name: str,
    source_path: str,
    chunk_size: int,
    chunk_overlap: int,
    document_key: str | None = None,
) -> list[DocumentChunk]:
    splitter = build_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)

    records: list[DocumentChunk] = []
    for index, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata or {})
        # document_key is a content hash of the source file, so it stays stable across
        # re-ingestion and re-chunking. Evaluation labels bind to it instead of chunk_id.
        if document_key:
            metadata["document_key"] = document_key
        records.append(
            DocumentChunk(
                document_id=document_id,
                collection_id=collection_id,
                chunk_id=f"{document_id}-{index}",
                chunk_index=index,
                chunk_text=chunk.page_content,
                source_name=source_name,
                source_path=source_path,
                metadata=metadata,
            )
        )
    return records
