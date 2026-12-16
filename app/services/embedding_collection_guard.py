"""Detect when a vector collection no longer belongs to the configured embedding model.

Changing embedding models invalidates a collection even when the vector width is unchanged:
the stored vectors and the new query vectors come from unrelated spaces, so similarity
between them is meaningless. Retrieval would keep returning results and quietly return the
wrong ones, which is worse than an error.

Nothing here resizes or reuses incompatible vectors. The only sound remedy is to re-embed
the corpus into a collection that belongs to the current model, so that is what the guard
reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
import re
from typing import Any

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def derive_collection_suffix(embedding_model: str, embedding_dim: int) -> str:
    """Build a collection-name suffix that changes whenever the model or width changes.

    A short model hash is included because two different models can share a width, and a
    name that only carries the width would let one silently occupy the other's collection.
    """
    normalized = _NON_ALNUM.sub("_", str(embedding_model or "").strip().lower()).strip("_")
    # Provider prefixes and version tags make raw model names long and often contain
    # characters Milvus rejects, so keep a readable head plus a stable hash.
    head = "_".join(part for part in normalized.split("_") if part)[:32].strip("_")
    digest = sha1(str(embedding_model or "").encode("utf-8")).hexdigest()[:6]
    return f"{head}_{embedding_dim}_{digest}" if head else f"{embedding_dim}_{digest}"


@dataclass
class CollectionCompatibility:
    compatible: bool
    collection_name: str
    embedding_model: str
    embedding_dim: int
    collection_dim: int | None = None
    collection_embedding_model: str | None = None
    reason: str | None = None
    remedy: str | None = None
    suggested_collection_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "collection_name": self.collection_name,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "collection_dim": self.collection_dim,
            "collection_embedding_model": self.collection_embedding_model,
            "reason": self.reason,
            "remedy": self.remedy,
            "suggested_collection_name": self.suggested_collection_name,
        }


def check_collection_compatibility(
    *,
    collection_dim: int | None,
    embedding_dim: int,
    collection_name: str,
    embedding_model: str,
    collection_embedding_model: str | None = None,
) -> CollectionCompatibility:
    """Decide whether the collection can serve queries from the current embedding model.

    ``collection_dim`` is None when the collection does not exist yet, which is compatible
    by definition: it will be created with the current model's width.
    """
    suggested = f"chatrobot_documents_{derive_collection_suffix(embedding_model, embedding_dim)}"
    remedy = (
        "Re-ingest the corpus with the current embedding model into a collection of its "
        f"own (for example MILVUS_COLLECTION={suggested}), then re-run. Do not pad or "
        "truncate vectors to match widths: the stored and query vectors come from "
        "different spaces and similarity between them is meaningless."
    )

    if collection_dim is None:
        return CollectionCompatibility(
            compatible=True,
            collection_name=collection_name,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )

    if int(collection_dim) != int(embedding_dim):
        return CollectionCompatibility(
            compatible=False,
            collection_name=collection_name,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            collection_dim=int(collection_dim),
            collection_embedding_model=collection_embedding_model,
            reason=(
                f"Collection '{collection_name}' stores dim={int(collection_dim)} vectors, "
                f"but embedding model '{embedding_model}' outputs dim={int(embedding_dim)}."
            ),
            remedy=remedy,
            suggested_collection_name=suggested,
        )

    if (
        collection_embedding_model
        and str(collection_embedding_model).strip().lower()
        != str(embedding_model).strip().lower()
    ):
        return CollectionCompatibility(
            compatible=False,
            collection_name=collection_name,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            collection_dim=int(collection_dim),
            collection_embedding_model=collection_embedding_model,
            reason=(
                f"Collection '{collection_name}' was built with embedding model "
                f"'{collection_embedding_model}', but '{embedding_model}' is configured. "
                "Equal vector widths do not make the two spaces comparable."
            ),
            remedy=remedy,
            suggested_collection_name=suggested,
        )

    return CollectionCompatibility(
        compatible=True,
        collection_name=collection_name,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        collection_dim=int(collection_dim),
        collection_embedding_model=collection_embedding_model,
    )
