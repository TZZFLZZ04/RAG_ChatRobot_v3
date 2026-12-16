"""One process and one model, offline files only. Start with python -m scripts.local_embedding_server."""
from __future__ import annotations

from hashlib import file_digest
import os
from threading import Lock
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.core.config import LOCAL_COLLECTION, QUERY_PREFIX, Settings
from app.services.local_embedding import check_vectors, identity, space_id

FILES = {
    "model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
}


class Request(BaseModel):
    mode: Literal["query", "document"]
    texts: list[str] = Field(min_length=1, max_length=8)
    space: str


def format_inputs(mode: str, texts: list[str]) -> list[str]:
    if mode == "query":
        if len(texts) != 1:
            raise ValueError("One query per inference.")
        return [QUERY_PREFIX + texts[0]]
    return texts


def require_device(device: str, torch) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE")


class Encoder:
    def __init__(self, settings: Settings):
        import torch
        import tokenizers
        import transformers

        self.s = settings
        self.torch = torch
        self.calls = 0
        self.device = settings.local_embedding_device
        require_device(self.device, torch)
        expected = identity(settings)
        for module in (torch, tokenizers, transformers):
            if module.__version__ != expected[module.__name__]:
                raise RuntimeError(f"Unexpected {module.__name__} version")
        path = settings.local_embedding_cache_dir / settings.local_embedding_revision
        for name, digest in FILES.items():
            with (path / name).open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Model file failed verification: {name}")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            path, padding_side="left", truncation_side="right", local_files_only=True, trust_remote_code=False)
        self.model = transformers.AutoModel.from_pretrained(
            path, dtype=getattr(torch, settings.local_embedding_dtype), attn_implementation="eager",
            local_files_only=True, trust_remote_code=False, use_safetensors=True).to(self.device).eval()
        self.sync()

    def sync(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def encode(self, mode: str, texts: list[str]) -> dict:
        start = perf_counter()
        torch = self.torch
        inputs = self.tokenizer(format_inputs(mode, texts), padding=True, truncation=True,
                                max_length=8192, return_tensors="pt").to(self.device)
        self.sync()
        forward = perf_counter()
        with torch.inference_mode():
            hidden = self.model(**inputs, use_cache=False).last_hidden_state
            self.sync()
            model_ms = (perf_counter()-forward)*1000
            vectors = torch.nn.functional.normalize(hidden[:, -1].float(), p=2, dim=1).cpu().tolist()
        check_vectors(vectors, len(texts))
        self.calls += 1
        return dict(vectors=vectors, identity=identity(self.s),
                    metrics=dict(model_ms=model_ms, encode_ms=(perf_counter()-start)*1000,
                                 tokens=inputs.input_ids.shape[1], sequence=self.calls))


def create_app(encoder: Encoder | None, error: str | None = None, cold_ms: float = 0.) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = Lock()

    @app.get("/health")
    def health():
        if error:
            return JSONResponse({"code": error}, status_code=503)
        import psutil
        torch = encoder.torch
        memory = psutil.Process().memory_info()
        gpu = encoder.device == "cuda"
        return dict(identity=identity(encoder.s), pid=os.getpid(), cold_ms=cold_ms, calls=encoder.calls,
                    device_name=torch.cuda.get_device_name() if gpu else "cpu", cuda=torch.version.cuda,
                    rss_bytes=memory.rss, peak_rss_bytes=getattr(memory, "peak_wset", None),
                    peak_gpu_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                    reserved_gpu_bytes=torch.cuda.max_memory_reserved() if gpu else None)

    @app.post("/encode")
    def encode(request: Request):
        if error:
            return JSONResponse({"code": error}, status_code=503)
        if request.space != space_id(encoder.s) or (request.mode == "query" and len(request.texts) != 1):
            raise HTTPException(409, "Model identity or query batch mismatch.")
        with lock:
            try:
                return encoder.encode(request.mode, request.texts)
            except encoder.torch.cuda.OutOfMemoryError:
                return JSONResponse({"code": "LOCAL_OOM"}, status_code=503)
    return app


def main() -> None:
    import uvicorn
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1")
    settings = Settings(_env_file=None, embedding_provider="local", vector_backend="milvus",
                        milvus_collection=LOCAL_COLLECTION, openai_api_key=None)
    start = perf_counter()
    try:
        encoder = Encoder(settings)
        app = create_app(encoder, cold_ms=(perf_counter()-start)*1000)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        code = "CUDA_UNAVAILABLE" if str(exc) == "CUDA_UNAVAILABLE" else "MODEL_LOAD_FAILED"
        app = create_app(None, "LOCAL_OOM" if type(exc).__name__ == "OutOfMemoryError" else code)
    uvicorn.run(app, host="127.0.0.1", port=urlsplit(settings.local_embedding_base_url).port,
                access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
