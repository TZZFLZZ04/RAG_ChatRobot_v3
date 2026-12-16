"""Preflight: is the configured collection usable by the configured embedding model?

Run before ingesting or evaluating. Exits non-zero on a mismatch so a pipeline stops before
spending tokens on work that would produce meaningless similarities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api import deps  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.services.embedding_collection_guard import (  # noqa: E402
    check_collection_compatibility,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the vector collection matches the configured embedding model."
    )
    parser.add_argument("--output", help="Optional path to write the check result as JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()

    if settings.vector_backend.lower() != "milvus":
        print(f"vector_backend={settings.vector_backend}: no collection dimension to check.")
        return 0

    # Probing the live model is the only way to learn its true width; a configured value
    # could disagree with what the endpoint actually returns.
    embeddings = deps.get_embedding_service().get_embeddings()
    embedding_dim = len(embeddings.embed_query("dimension probe"))

    from pymilvus import Collection, connections, utility

    connections.connect(alias="preflight", **settings.effective_milvus_connection_args)
    collection_dim = None
    if utility.has_collection(settings.milvus_collection, using="preflight"):
        collection = Collection(settings.milvus_collection, using="preflight")
        field = next(
            (item for item in collection.schema.fields if item.name == "embedding"), None
        )
        raw_dim = getattr(field, "params", {}).get("dim") if field else None
        collection_dim = int(raw_dim) if raw_dim else None

    result = check_collection_compatibility(
        collection_dim=collection_dim,
        embedding_dim=embedding_dim,
        collection_name=settings.milvus_collection,
        embedding_model=(settings.local_embedding_model if settings.embedding_provider == "local"
                         else settings.openai_embedding_model),
    )

    print(f"embedding model : {result.embedding_model} (dim={result.embedding_dim})")
    print(f"collection      : {result.collection_name} (dim={result.collection_dim})")
    print(f"compatible      : {result.compatible}")
    if not result.compatible:
        print(f"reason          : {result.reason}")
        print(f"remedy          : {result.remedy}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"written to {output_path}")

    return 0 if result.compatible else 1


if __name__ == "__main__":
    raise SystemExit(main())
