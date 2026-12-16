"""Loopback-only Qwen client, with no provider credentials or fallback."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from time import perf_counter

import httpx

from app.core.config import QUERY_PREFIX, Settings
from app.core.exceptions import ServiceUnavailableError


def identity(s: Settings) -> dict:
    return dict(provider="local", model=s.local_embedding_model, revision=s.local_embedding_revision,
                dimension=s.local_embedding_dimension, device=s.local_embedding_device,
                dtype=s.local_embedding_dtype, pooling="last_nonpad", normalization="l2-float32",
                template="qwen-web-v1", prefix_sha256=sha256(QUERY_PREFIX.encode()).hexdigest(),
                documents="raw", query_batch=1, document_batch=s.local_embedding_batch_size,
                max_length=8192, padding="left", truncation="right", attention="eager",
                transformers="4.57.6", tokenizers="0.22.2", torch="2.3.0+cu118")


def space_id(s: Settings) -> str:
    return sha256(json.dumps(identity(s), sort_keys=True).encode()).hexdigest()


def check_vectors(vectors: list, count: int) -> None:
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError("Unexpected embedding count.")
    for vector in vectors:
        if (not isinstance(vector, list) or len(vector) != 1024
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)
                or not math.isclose(math.hypot(*vector), 1., abs_tol=1e-5)):
            raise ValueError("Expected a finite unit vector of dimension 1024.")


class LocalEmbeddings:
    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None):
        if settings.embedding_provider != "local":
            raise ValueError("Local provider must be explicitly selected.")
        self.settings = settings
        self.client = httpx.Client(base_url=settings.local_embedding_base_url,
                                   timeout=settings.local_embedding_timeout, transport=transport,
                                   trust_env=False, follow_redirects=False)
        self.ready = False
        self.last_metrics: dict = {}

    def _request(self, path: str, payload: dict | None = None) -> dict:
        try:
            r = self.client.get(path) if payload is None else self.client.post(path, json=payload)
            if r.status_code == 503:
                code = r.json().get("code")
                if code in {"CUDA_UNAVAILABLE", "MODEL_LOAD_FAILED", "LOCAL_OOM"}:
                    raise ServiceUnavailableError(code, "Local model unavailable.")
            r.raise_for_status()
            data = r.json()
        except httpx.TimeoutException as exc:
            raise ServiceUnavailableError("LOCAL_TIMEOUT", "Local embedding timed out.") from exc
        except httpx.RequestError as exc:
            raise ServiceUnavailableError("LOCAL_UNAVAILABLE", "Local service unreachable.") from exc
        except (httpx.HTTPStatusError, ValueError) as exc:
            raise ServiceUnavailableError("LOCAL_RESPONSE", "Invalid local response.") from exc
        if data.get("identity") != identity(self.settings):
            raise ServiceUnavailableError("LOCAL_IDENTITY", "Local embedding identity mismatch.")
        return data

    def health(self) -> dict:
        result = self._request("/health")
        self.ready = True
        return result

    def _encode(self, mode: str, texts: list[str]) -> list[list[float]]:
        if not self.ready:
            self.health()
        start = perf_counter()
        data = self._request("/encode", dict(mode=mode, texts=texts, space=space_id(self.settings)))
        vectors = data["vectors"]
        check_vectors(vectors, len(texts))
        self.last_metrics = dict(data["metrics"], client_ms=(perf_counter()-start)*1000)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._encode("query", [text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        size = self.settings.local_embedding_batch_size
        return [v for i in range(0, len(texts), size)
                for v in self._encode("document", texts[i:i+size])]

    def close(self) -> None:
        self.client.close()
