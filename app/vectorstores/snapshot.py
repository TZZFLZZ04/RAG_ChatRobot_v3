"""Canonical content and float32 vector digests for Milvus release checks."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
import struct


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


COLUMNS = ["id", "collection_id", "document_id", "chunk_id", "chunk_index", "text",
           "source_name", "source_path", "metadata_json", "embedding", "created_at"]


def snapshot(rows: list[dict], dimension: int) -> dict:
    content, vectors = sha256(), sha256()
    require(rows and len({r["chunk_id"] for r in rows}) == len(rows), "Empty or duplicate chunks.")
    for row in sorted(rows, key=lambda r: r["chunk_id"]):
        require(row["id"] == row["chunk_id"] and row["metadata_json"].get("document_key")
                and row["text"].strip(), "Missing source identity or text.")
        vector = row["embedding"]
        require(len(vector) == dimension and 0 < math.hypot(*vector) < math.inf, "Invalid stored embedding.")
        if dimension == 1024:
            require(math.isclose(math.hypot(*vector), 1., abs_tol=1e-5), "Non-unit local embedding.")
        content.update(json.dumps([row[k] for k in COLUMNS if k != "embedding"],
                                  sort_keys=True, allow_nan=False).encode())
        vectors.update(struct.pack(f"<{dimension}f", *vector))
    digest = sha256(content.digest() + vectors.digest()).hexdigest()
    return dict(rows=len(rows), documents=sorted(Counter(r["document_id"] for r in rows).values()),
                dimension=dimension, content=content.hexdigest(), vectors=vectors.hexdigest(), digest=digest)


def read_rows(collection, collection_id: str) -> list[dict]:
    from app.vectorstores.milvus_store import MilvusVectorStoreBackend

    escaped = MilvusVectorStoreBackend._escape(collection_id)
    return collection.query(expr=f'collection_id == "{escaped}"', output_fields=COLUMNS,
                            consistency_level="Strong")
