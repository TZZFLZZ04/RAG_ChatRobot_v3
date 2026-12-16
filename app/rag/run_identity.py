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


def embedding_identity(settings: Settings) -> dict:
    if settings.embedding_provider == "local":
        from app.services.local_embedding import identity

        info = identity(settings)
        endpoint = settings.local_embedding_base_url
    else:
        endpoint = settings.openai_base_url
        info = dict(provider="cloud", model=settings.openai_embedding_model,
                    dimension=4096 if settings.openai_embedding_model == "qwen3-embedding-8b" else None,
                    revision=None, dtype=None, normalization=None, template="raw",
                    encoding=settings.openai_embedding_encoding_format)
    return dict(info, endpoint_sha256=sha256(endpoint.encode()).hexdigest(),
                index_sha256=settings.embedding_index_sha256,
                candidate_multiplier=settings.rag_hybrid_candidate_multiplier,
                rrf_k=settings.rag_hybrid_rrf_k, keyword_threshold=settings.rag_keyword_score_threshold,
                score_threshold=settings.rag_score_threshold, metric=settings.milvus_metric_type,
                consistency=settings.milvus_consistency_level, index_type=settings.milvus_index_type)


def config_snapshot(settings: Settings | None, collection_id: str | None) -> RagRunConfigSnapshot:
    endpoint = getattr(settings, "openai_base_url", None)
    space = embedding_identity(settings) if isinstance(settings, Settings) else None
    return RagRunConfigSnapshot(
        embedding_identity=space,
        vector_backend=getattr(settings, "vector_backend", None),
        embedding_model=space["model"] if space else getattr(settings, "openai_embedding_model", None),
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
    if settings.embedding_provider == "local" and not settings.embedding_index_sha256:
        raise ValueError("Local release requires a verified index snapshot.")
    return {
        **config_snapshot(settings, collection_id).model_dump(exclude={"dataset_sha256"}),
        "top_k": settings.rag_top_k, "dataset_path": dataset_path,
        "measurement_mode": "end_to_end", "answer_mode": "generate", "judge_mode": "off", "judge_model": None,
    }
