"""Non-secret evidence shared by the submitting CLI and the evaluating worker."""
from __future__ import annotations

from hashlib import sha256
import json

from app.core.config import PROJECT_ROOT, Settings
from app.schemas.rag_eval import RagEvaluationDataset, RagRunConfigSnapshot


def workspace_fingerprint() -> str:
    paths = [*(PROJECT_ROOT / "app").rglob("*.py"),
             *(PROJECT_ROOT / "scripts").glob("*.py"),
             *(PROJECT_ROOT / name for name in ("requirements.txt", "Dockerfile", "docker-compose.yml"))]
    digest = sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(PROJECT_ROOT).as_posix()):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def worker_commit() -> str | None:
    # Baked at build time. Runtime env_file or Celery payloads cannot relabel an old image.
    path = PROJECT_ROOT / ".build-commit"
    if not path.is_file():
        return None
    return path.read_text(encoding="ascii").strip() or None


def report_digest(value: dict | list) -> str:
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def config_snapshot(settings: Settings | None, collection_id: str | None) -> RagRunConfigSnapshot:
    endpoint = getattr(settings, "openai_base_url", None)
    return RagRunConfigSnapshot(
        vector_backend=getattr(settings, "vector_backend", None),
        embedding_model=getattr(settings, "openai_embedding_model", None),
        answer_model=getattr(settings, "openai_model", None),
        endpoint_sha256=sha256(endpoint.encode()).hexdigest() if endpoint else None,
        milvus_collection=getattr(settings, "milvus_collection", None),
        application_collection_id=collection_id,
        chunk_size=getattr(settings, "rag_chunk_size", None),
        chunk_overlap=getattr(settings, "rag_chunk_overlap", None),
        hybrid_search=getattr(settings, "rag_use_hybrid_search", None),
        rerank=getattr(settings, "rag_use_rerank", None),
        max_context_chars=getattr(settings, "rag_max_context_chars", None),
        context_max_chunks=getattr(settings, "rag_context_max_chunks", None),
    )


def effective_search(snapshot: RagRunConfigSnapshot, dataset: RagEvaluationDataset,
                     hybrid: bool | None, rerank: bool | None) -> None:
    for key, field, override in (("hybrid_search", "use_hybrid_search", hybrid),
                                 ("rerank", "use_rerank", rerank)):
        values = {
            next((v for v in (override, getattr(case, field), getattr(dataset, f"default_{field}"),
                              getattr(snapshot, key)) if v is not None), None)
            for case in dataset.cases
        }
        setattr(snapshot, key, values.pop() if len(values) == 1 else None)


def release_config(settings: Settings, *, dataset_path: str, collection_id: str) -> dict:
    return {
        **config_snapshot(settings, collection_id).model_dump(exclude={"dataset_sha256"}),
        "top_k": settings.rag_top_k, "dataset_path": dataset_path,
        "answer_mode": "generate", "judge_mode": "off", "judge_model": None,
    }
