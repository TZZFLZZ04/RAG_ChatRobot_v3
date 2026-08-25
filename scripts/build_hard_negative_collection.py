"""Build a multi-document evaluation collection with topically adjacent distractors.

The existing eval collection holds one document, so `source_match` is 1.0 by construction —
every retrieved chunk necessarily comes from the only source present. That metric therefore
cannot fail, and cannot show a wrong-source retrieval (proces.md §10 phase 6).

This builds a *separate* collection so the single-document one stays untouched and its
recorded numbers remain reproducible. The same evaluation questions run against it, and now
source attribution can genuinely be wrong.

Distractors must be topically adjacent to be hard: an unrelated document is trivially
excluded by dense retrieval and would leave source_match at 1.0 anyway.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.path_utils import normalize_document_storage_path  # noqa: E402
from app.db.session import get_session_factory, init_db  # noqa: E402
from app.repositories.collection_repository import CollectionRepository  # noqa: E402
from app.repositories.document_repository import DocumentRepository  # noqa: E402
from app.repositories.user_repository import UserRepository  # noqa: E402
from app.schemas.collection import CollectionCreateRequest  # noqa: E402
from app.services.collection_service import CollectionService  # noqa: E402
from app.services.embedding_service import EmbeddingService  # noqa: E402
from app.services.ingestion_service import IngestionService  # noqa: E402
from app.services.vector_store_service import VectorStoreService  # noqa: E402


_UPLOAD_PREFIX = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_", re.IGNORECASE
)


def strip_upload_prefix(filename: str) -> str:
    """Drop the `<uuid>_` prefix that the upload path adds to stored files."""
    return _UPLOAD_PREFIX.sub("", filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest an eval document plus adjacent distractors into a new collection."
    )
    parser.add_argument(
        "--collection-name",
        default="deepseek-hard-negative-eval",
        help="Collection to create or reuse.",
    )
    parser.add_argument(
        "--file",
        action="append",
        required=True,
        dest="files",
        metavar="PATH",
        help="Document to ingest, relative to the repo root. Repeat per document.",
    )
    parser.add_argument(
        "--owner-username",
        default="local_admin",
        help="Existing user that will own the collection.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be ingested and how many chunks, without embedding.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    init_db()

    paths: list[Path] = []
    for raw in args.files:
        path = (PROJECT_ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw)
        if not path.is_file():
            print(f"missing file: {raw}", file=sys.stderr)
            return 2
        if path.stat().st_size == 0:
            print(f"empty file: {raw}", file=sys.stderr)
            return 2
        paths.append(path)

    if args.dry_run:
        # Chunking is local, so the cost of a real run can be reported without spending it.
        from app.rag.loaders import load_documents_from_path
        from app.rag.splitters import split_documents

        total = 0
        for path in paths:
            chunks = split_documents(
                load_documents_from_path(path),
                collection_id="dry",
                document_id="dry",
                source_name=path.name,
                source_path=str(path),
                chunk_size=settings.rag_chunk_size,
                chunk_overlap=settings.rag_chunk_overlap,
            )
            total += len(chunks)
            print(f"{path.name}: {len(chunks)} chunks")
        batch = max(getattr(settings, "openai_embedding_batch_size", 32), 1)
        print(f"total {total} chunks -> ~{-(-total // batch)} embedding requests (batch={batch})")
        return 0

    user_repository = UserRepository(get_session_factory())
    owner = user_repository.get_by_username(args.owner_username)
    if not owner:
        print(f"owner '{args.owner_username}' not found", file=sys.stderr)
        return 2

    collection_service = CollectionService(settings=settings)
    existing = CollectionRepository(get_session_factory()).get_by_name(args.collection_name)
    collection = existing or collection_service.create_collection(
        CollectionCreateRequest(
            name=args.collection_name,
            description="Multi-document eval collection with topically adjacent distractors.",
        ),
        owner_id=owner["id"],
    )
    print(f"collection: {collection['name']} ({collection['id']})")

    document_repository = DocumentRepository(get_session_factory())
    ingestion_service = IngestionService(
        settings=settings,
        document_repository=document_repository,
        vector_store_service=VectorStoreService(
            settings=settings,
            embedding_service=EmbeddingService(settings),
        ),
    )

    already = {
        item["filename"]: item
        for item in document_repository.list_documents(collection_id=collection["id"])
    }

    for path in paths:
        if path.name in already and already[path.name]["status"] == "indexed":
            # Re-embedding an unchanged document would spend tokens for no change.
            print(f"skip (already indexed): {path.name}")
            continue

        now = datetime.now(timezone.utc).isoformat()
        record = {
            "id": str(uuid4()),
            "owner_id": owner["id"],
            "collection_id": collection["id"],
            # Files in data/raw carry an upload UUID prefix, but datasets reference the
            # original filename in expected_sources and in evidence source_name. Storing the
            # prefixed name would make source metrics incomparable with the existing
            # collection, which holds the unprefixed form.
            "filename": strip_upload_prefix(path.name),
            "file_path": normalize_document_storage_path(str(path), settings),
            "file_type": path.suffix.lower().lstrip("."),
            "file_size": path.stat().st_size,
            "status": "uploaded",
            "chunk_count": 0,
            "error_message": None,
            "created_at": now,
            "updated_at": now,
        }
        document_repository.save(record)
        result = ingestion_service.ingest_document(record["id"])
        print(f"ingested {path.name}: status={result['status']} chunks={result['chunk_count']}")
        if result["status"] != "indexed":
            print(f"  error: {result.get('error_message')}", file=sys.stderr)
            return 1

    print(f"\ncollection_id={collection['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
