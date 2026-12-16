from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from threading import RLock
from typing import Any
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.rag.retrieval import compute_keyword_score
from app.schemas.chat import RetrievedChunk
from app.schemas.common import DocumentChunk


@dataclass
class _MilvusSymbols:
    Collection: Any
    CollectionSchema: Any
    DataType: Any
    FieldSchema: Any
    connections: Any
    utility: Any


def _load_milvus_symbols() -> _MilvusSymbols:
    try:
        from pymilvus import (  # type: ignore import-not-found
            Collection,
            CollectionSchema,
            DataType,
            FieldSchema,
            connections,
            utility,
        )
    except ImportError as exc:  # pragma: no cover - depends on optional dependency
        raise ServiceUnavailableError(
            code="MILVUS_DEPENDENCY_MISSING",
            message="pymilvus is required when VECTOR_BACKEND=milvus.",
        ) from exc

    return _MilvusSymbols(
        Collection=Collection,
        CollectionSchema=CollectionSchema,
        DataType=DataType,
        FieldSchema=FieldSchema,
        connections=connections,
        utility=utility,
    )


class MilvusVectorStoreBackend:
    def __init__(self, settings: Settings, embeddings):
        self.settings = settings
        self.embeddings = embeddings
        self._symbols: _MilvusSymbols | None = None
        self._alias = f"chatrobot-milvus-{uuid4().hex}"
        self._pid = os.getpid()
        self._connected = False
        self._collection = None
        self._collection_dim: int | None = None
        self._cache_lock = RLock()

    @property
    def symbols(self) -> _MilvusSymbols:
        if self._symbols is None:
            self._symbols = _load_milvus_symbols()
        return self._symbols

    @staticmethod
    def _escape(value: str) -> str:
        """Escape a value for interpolation into a Milvus filter expression.

        Backslashes are escaped first so a trailing backslash cannot consume the closing
        quote. Single quotes are escaped too because Milvus accepts either quote style as a
        string delimiter. Newlines and control characters cannot appear in a legitimate
        identifier and have no safe escaping here, so they are rejected rather than passed
        through in a form that depends on the parser's tolerance.
        """
        if not isinstance(value, str):
            raise TypeError(f"Milvus expression values must be str, got {type(value).__name__}.")
        if any(character in value for character in "\n\r\t\x00"):
            raise ValueError("Milvus expression values must not contain control characters.")
        return (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("'", "\\'")
        )

    @staticmethod
    def _timestamp() -> int:
        return int(datetime.now(timezone.utc).timestamp())

    def _connect(self) -> None:
        with self._cache_lock:
            current_pid = os.getpid()
            if current_pid != self._pid:
                self._pid = current_pid
                self._alias = f"chatrobot-milvus-{uuid4().hex}"
                self._connected = False
                self._collection = None
                self._collection_dim = None

            connections = self.symbols.connections
            connection_alive = self._connected
            if connection_alive and hasattr(connections, "has_connection"):
                try:
                    connection_alive = bool(connections.has_connection(self._alias))
                except Exception:
                    connection_alive = False
            if connection_alive:
                return

            try:
                connections.connect(
                    alias=self._alias,
                    **self.settings.effective_milvus_connection_args,
                )
            except Exception as exc:  # pragma: no cover - depends on runtime infra
                raise ServiceUnavailableError(
                    code="MILVUS_CONNECTION_FAILED",
                    message=f"Could not connect to Milvus: {exc}",
                ) from exc
            self._connected = True
            self._collection = None
            self._collection_dim = None

    def space_description(self) -> str:
        if self.settings.embedding_provider == "local":
            from app.services.local_embedding import space_id
            return "ChatRobot local " + space_id(self.settings)
        return "ChatRobot document chunks"

    def check_space(self, collection, dimension: int | None) -> None:
        if self.settings.embedding_provider == "local":
            if dimension != self.settings.local_embedding_dimension:
                self._raise_dimension_mismatch(self.settings.local_embedding_dimension, dimension)
            if collection.description != self.space_description():
                raise ValueError("Milvus collection embedding identity mismatch.")

    def _ensure_collection(self, embedding_dim: int, *, create_only: bool = False):
        with self._cache_lock:
            if self.settings.embedding_provider == "local" and embedding_dim != 1024:
                self._raise_dimension_mismatch(1024, embedding_dim)
            if create_only and self._collection is not None:
                raise ValueError("Refusing to append to an existing collection.")
            self._connect()
            if self._collection is not None:
                if self._collection_dim and int(self._collection_dim) != int(embedding_dim):
                    self._raise_dimension_mismatch(embedding_dim, self._collection_dim)
                return self._collection

            symbols = self.symbols
            collection_name = self.settings.milvus_collection

            if symbols.utility.has_collection(collection_name, using=self._alias):
                if create_only:
                    raise ValueError("Target appeared during encoding. Refusing to append.")
                collection = symbols.Collection(collection_name, using=self._alias)
                vector_field = next(
                    (field for field in collection.schema.fields if field.name == "embedding"),
                    None,
                )
                existing_dim = getattr(vector_field, "params", {}).get("dim") if vector_field else None
                self.check_space(collection, existing_dim)
                if existing_dim and int(existing_dim) != int(embedding_dim):
                    self._raise_dimension_mismatch(embedding_dim, existing_dim)
                collection.load()
                self._collection = collection
                self._collection_dim = int(existing_dim) if existing_dim else embedding_dim
                return collection

            fields = [
                symbols.FieldSchema(
                    name="id",
                    dtype=symbols.DataType.VARCHAR,
                    is_primary=True,
                    auto_id=False,
                    max_length=64,
                ),
                symbols.FieldSchema(
                    name="collection_id",
                    dtype=symbols.DataType.VARCHAR,
                    max_length=64,
                ),
                symbols.FieldSchema(
                    name="document_id",
                    dtype=symbols.DataType.VARCHAR,
                    max_length=64,
                ),
                symbols.FieldSchema(
                    name="chunk_id",
                    dtype=symbols.DataType.VARCHAR,
                    max_length=128,
                ),
                symbols.FieldSchema(name="chunk_index", dtype=symbols.DataType.INT64),
                symbols.FieldSchema(
                    name="text",
                    dtype=symbols.DataType.VARCHAR,
                    max_length=self.settings.milvus_text_max_length,
                ),
                symbols.FieldSchema(
                    name="source_name",
                    dtype=symbols.DataType.VARCHAR,
                    max_length=self.settings.milvus_source_name_max_length,
                ),
                symbols.FieldSchema(
                    name="source_path",
                    dtype=symbols.DataType.VARCHAR,
                    max_length=self.settings.milvus_path_max_length,
                ),
                symbols.FieldSchema(name="metadata_json", dtype=symbols.DataType.JSON),
                symbols.FieldSchema(
                    name="embedding",
                    dtype=symbols.DataType.FLOAT_VECTOR,
                    dim=embedding_dim,
                ),
                symbols.FieldSchema(name="created_at", dtype=symbols.DataType.INT64),
            ]
            schema = symbols.CollectionSchema(
                fields=fields,
                description=self.space_description(),
                enable_dynamic_field=False,
            )
            collection = symbols.Collection(
                name=collection_name,
                schema=schema,
                using=self._alias,
                consistency_level=self.settings.milvus_consistency_level,
            )
            collection.create_index(
                field_name="embedding",
                index_params={
                    "index_type": self.settings.milvus_index_type,
                    "metric_type": self.settings.milvus_metric_type,
                    "params": {},
                },
            )
            collection.load()
            self._collection = collection
            self._collection_dim = embedding_dim
            return collection

    def _raise_dimension_mismatch(self, embedding_dim: int, existing_dim: int) -> None:
        raise ServiceUnavailableError(
            code="MILVUS_DIMENSION_MISMATCH",
            message=(
                f"Milvus collection '{self.settings.milvus_collection}' expects dim={existing_dim}, "
                f"but the current embedding model outputs dim={embedding_dim}."
            ),
        )

    def _get_collection_if_exists(self):
        with self._cache_lock:
            self._connect()
            if self._collection is not None:
                return self._collection
            symbols = self.symbols
            collection_name = self.settings.milvus_collection
            if not symbols.utility.has_collection(collection_name, using=self._alias):
                return None
            collection = symbols.Collection(collection_name, using=self._alias)
            collection.load()
            vector_field = next(
                (field for field in collection.schema.fields if field.name == "embedding"),
                None,
            )
            existing_dim = getattr(vector_field, "params", {}).get("dim") if vector_field else None
            self.check_space(collection, existing_dim)
            self._collection = collection
            self._collection_dim = int(existing_dim) if existing_dim else None
            return collection

    def index_digest(self, collection_id: str) -> str:
        from app.vectorstores.snapshot import read_rows, snapshot

        try:
            collection = self._get_collection_if_exists()
            if collection is None or not self._collection_dim:
                raise ValueError("Missing Milvus index snapshot.")
            return snapshot(read_rows(collection, collection_id), self._collection_dim)["digest"]
        finally:
            if self._connected:
                self.symbols.connections.disconnect(self._alias)
                self._connected = False

    def _normalize_score(self, raw_score: float) -> float:
        metric = self.settings.milvus_metric_type.upper()
        if metric in {"COSINE", "IP"}:
            return float(raw_score)
        return 1.0 / (1.0 + float(raw_score))

    def add_documents(self, collection_id: str, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0

        texts = [chunk.chunk_text for chunk in chunks]
        vectors = self.embeddings.embed_documents(texts)
        if not vectors:
            return 0

        collection = self._ensure_collection(len(vectors[0]))
        payload = [
            [chunk.chunk_id for chunk in chunks],
            [collection_id for _ in chunks],
            [chunk.document_id for chunk in chunks],
            [chunk.chunk_id for chunk in chunks],
            [chunk.chunk_index for chunk in chunks],
            texts,
            [chunk.source_name for chunk in chunks],
            [chunk.source_path for chunk in chunks],
            [chunk.metadata for chunk in chunks],
            vectors,
            [self._timestamp() for _ in chunks],
        ]
        collection.insert(payload)
        collection.flush()
        return len(chunks)

    def similarity_search(
        self,
        collection_id: str,
        query: str,
        top_k: int,
        score_threshold: float = 0.0,
    ) -> list[RetrievedChunk]:
        vector = self.embeddings.embed_query(query)
        return self.similarity_search_by_vector(
            collection_id=collection_id,
            query_vector=vector,
            top_k=top_k,
            score_threshold=score_threshold,
        )

    def similarity_search_by_vector(
        self,
        collection_id: str,
        query_vector: list[float],
        top_k: int,
        score_threshold: float = 0.0,
    ) -> list[RetrievedChunk]:
        collection = self._get_collection_if_exists()
        if collection is None:
            return []
        if self._collection_dim and self._collection_dim != len(query_vector):
            self._raise_dimension_mismatch(len(query_vector), self._collection_dim)
        expr = f'collection_id == "{self._escape(collection_id)}"'
        results = collection.search(
            data=[query_vector],
            anns_field="embedding",
            param={
                "metric_type": self.settings.milvus_metric_type,
                "params": {},
            },
            limit=top_k,
            expr=expr,
            output_fields=[
                "collection_id",
                "document_id",
                "chunk_id",
                "chunk_index",
                "text",
                "source_name",
                "source_path",
                "metadata_json",
            ],
        )

        retrieved: list[RetrievedChunk] = []
        for hit in results[0]:
            score = self._normalize_score(hit.score)
            if score < score_threshold:
                continue
            entity = hit.entity
            metadata = entity.get("metadata_json") or {}
            retrieved.append(
                RetrievedChunk(
                    document_id=entity.get("document_id"),
                    chunk_id=entity.get("chunk_id"),
                    source_name=entity.get("source_name"),
                    source_path=entity.get("source_path"),
                    chunk_index=int(entity.get("chunk_index", 0)),
                    score=score,
                    content=entity.get("text"),
                    metadata=metadata,
                )
            )
        return retrieved

    def delete_by_document_id(self, collection_id: str, document_id: str) -> int:
        collection = self._get_collection_if_exists()
        if collection is None:
            return 0
        expr = (
            f'collection_id == "{self._escape(collection_id)}" and '
            f'document_id == "{self._escape(document_id)}"'
        )
        existing = collection.query(expr=expr, output_fields=["id"])
        if not existing:
            return 0

        collection.delete(expr=expr)
        collection.flush()
        return len(existing)

    def keyword_search(
        self,
        collection_id: str,
        query: str,
        top_k: int,
        score_threshold: float = 0.0,
    ) -> list[RetrievedChunk]:
        collection = self._get_collection_if_exists()
        if collection is None:
            return []
        expr = f'collection_id == "{self._escape(collection_id)}"'
        rows = collection.query(
            expr=expr,
            output_fields=[
                "collection_id",
                "document_id",
                "chunk_id",
                "chunk_index",
                "text",
                "source_name",
                "source_path",
                "metadata_json",
            ],
        )

        results: list[RetrievedChunk] = []
        for row in rows:
            score = compute_keyword_score(
                query,
                content=row.get("text", ""),
                source_name=row.get("source_name", ""),
            )
            if score < score_threshold:
                continue

            results.append(
                RetrievedChunk(
                    document_id=row.get("document_id", ""),
                    chunk_id=row.get("chunk_id", ""),
                    source_name=row.get("source_name", ""),
                    source_path=row.get("source_path", ""),
                    chunk_index=int(row.get("chunk_index", 0)),
                    score=score,
                    content=row.get("text", ""),
                    metadata=row.get("metadata_json") or {},
                )
            )

        results.sort(
            key=lambda item: (float(item.score or 0.0), -int(item.chunk_index)),
            reverse=True,
        )
        return results[:top_k]

    def list_document_chunks(
        self,
        collection_id: str,
        document_id: str,
        limit: int | None = None,
    ) -> list[DocumentChunk]:
        collection = self._get_collection_if_exists()
        if collection is None:
            return []
        expr = (
            f'collection_id == "{self._escape(collection_id)}" and '
            f'document_id == "{self._escape(document_id)}"'
        )
        rows = collection.query(
            expr=expr,
            output_fields=[
                "collection_id",
                "document_id",
                "chunk_id",
                "chunk_index",
                "text",
                "source_name",
                "source_path",
                "metadata_json",
            ],
        )

        chunks = [
            DocumentChunk(
                document_id=row.get("document_id", document_id),
                collection_id=row.get("collection_id", collection_id),
                chunk_id=row.get("chunk_id", ""),
                chunk_index=int(row.get("chunk_index", 0)),
                chunk_text=row.get("text", ""),
                source_name=row.get("source_name", ""),
                source_path=row.get("source_path", ""),
                metadata=row.get("metadata_json") or {},
            )
            for row in rows
        ]
        chunks.sort(key=lambda item: item.chunk_index)
        if limit is not None:
            return chunks[:limit]
        return chunks
