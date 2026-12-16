"""Create once, never overwrite. Run as python -m scripts.local_collection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import Settings, LOCAL_COLLECTION
from app.services.local_embedding import LocalEmbeddings, check_vectors, identity
from app.vectorstores.milvus_store import MilvusVectorStoreBackend
from app.vectorstores.snapshot import COLUMNS, read_rows, snapshot
from scripts.freeze_rag_baseline import write_new
from scripts.release_validation import require


def copy_rows(rows: list[dict], vectors: list[list[float]]) -> list[dict]:
    check_vectors(vectors, len(rows))
    return [dict(row, embedding=v) for row, v in zip(rows, vectors, strict=True)]


def verify_existing(old: list[dict], new: list[dict]) -> None:
    require(snapshot(old, len(old[0]["embedding"]))["content"] == snapshot(new, 1024)["content"],
            "Partial or conflicting target. Preserved without modification.")


def settings_for_local() -> Settings:
    s = Settings(embedding_provider="local", vector_backend="milvus", milvus_collection=LOCAL_COLLECTION,
                 openai_api_key=None, langsmith_tracing_enabled=False, observability_tracing_enabled=False)
    require(not s.milvus_uri and s.milvus_host in ("127.0.0.1", "localhost")
            and s.local_embedding_base_url.startswith("http://127.0.0.1:"), "Host-only experiment.")
    require((s.rag_top_k, s.rag_hybrid_candidate_multiplier, s.rag_hybrid_rrf_k, s.rag_score_threshold,
             s.rag_keyword_score_threshold, s.rag_context_max_chunks, s.rag_max_context_chars,
             s.rag_use_hybrid_search, s.rag_use_rerank, s.milvus_metric_type, s.milvus_index_type)
            == (20, 3, 60, 0., 0.2, 12, 8000, True, True, "COSINE", "AUTOINDEX"),
            "Experiment configuration changed.")
    return s


def build(collection_id: str, output: Path) -> None:
    s = settings_for_local()
    source = Settings(openai_api_key=None)
    require(source.embedding_provider == "cloud" and source.milvus_collection != LOCAL_COLLECTION
            and source.effective_milvus_connection_args == s.effective_milvus_connection_args,
            "Require distinct collections on the same local Milvus server.")
    require(not output.exists(), "Choose a fresh manifest path.")
    client = LocalEmbeddings(s)
    health = client.health()
    target = MilvusVectorStoreBackend(s, client)
    original = MilvusVectorStoreBackend(source, None)._get_collection_if_exists()
    require(original is not None, "Source unavailable.")
    old = read_rows(original, collection_id)
    before = snapshot(old, 4096)
    require(before["documents"] == [75, 86, 147], "Unexpected source. Check the corpus.")
    current = target._get_collection_if_exists()
    created = current is None
    if created:
        vectors = client.embed_documents([r["text"] for r in old])
        new = copy_rows(old, vectors)
        verify_existing(old, new)
        require(snapshot(read_rows(original, collection_id), 4096) == before, "Source changed during encoding.")
        current = target._ensure_collection(1024, create_only=True)
        result = current.insert([[row[k] for row in new] for k in COLUMNS])
        current.flush()
        require(result.insert_count == len(new), "Incomplete insert. Inspect target before proceeding.")
    actual = read_rows(current, collection_id)
    verify_existing(old, actual)
    require(current.query(expr="", output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"]
            == len(actual), "Unexpected additional logical data.")
    after = snapshot(actual, 1024)
    if created:
        require(snapshot(new, 1024) == after, "Stored vectors differ from freshly encoded vectors.")
    require(snapshot(read_rows(original, collection_id), 4096) == before, "Source snapshot changed.")
    report = dict(source=source.milvus_collection, target=LOCAL_COLLECTION, logical=collection_id,
                  original=before, local=after, source_unchanged=True, created=created,
                  identity=identity(s), initial=health, final=client.health(), indexes=current.indexes[0].params)
    write_new(output, report)
    print(json.dumps(report, ensure_ascii=False))
    client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.collection_id, args.output)
