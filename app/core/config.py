from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


LOCAL_COLLECTION = "chatrobot_documents_qwen3_local_1024"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


class Settings(BaseSettings):
    embedding_provider: Literal["cloud", "local"] = "cloud"
    local_embedding_model: Literal[QWEN_MODEL] = QWEN_MODEL
    local_embedding_revision: Literal[QWEN_REVISION] = QWEN_REVISION
    local_embedding_device: Literal["cuda", "cpu"] = "cuda"
    local_embedding_dtype: Literal["float16", "float32"] = "float16"
    local_embedding_dimension: int = Field(default=1024, ge=1024, le=1024)
    local_embedding_batch_size: int = Field(default=1, ge=1, le=8)
    local_embedding_base_url: str = "http://127.0.0.1:8876"
    local_embedding_cache_dir: Path = Path("tmp/qwen")
    local_embedding_timeout: float = Field(default=60, gt=0)
    embedding_index_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")

    app_name: str = "ChatRobot Enterprise RAG"
    app_env: str = "dev"
    app_debug: bool = True
    api_prefix: str = "/api/v1"
    observability_log_json: bool = True
    observability_metrics_enabled: bool = True
    observability_tracing_enabled: bool = False
    observability_service_name: str | None = None
    observability_otlp_endpoint: str = "http://localhost:4318/v1/traces"
    # Cloud tracing to LangSmith, off unless deliberately turned on. langchain activates its
    # tracer purely from the ambient LANGCHAIN_TRACING_V2 / LANGSMITH_TRACING environment
    # variables, so an inherited shell or CI variable is enough to start shipping queries,
    # answers and retrieved source text to a third party with nothing in the code saying so.
    # This flag makes the decision explicit and local: while it is False, startup clears
    # those variables instead of trusting that nobody set them (proces.md §9.3, §9.7).
    langsmith_tracing_enabled: bool = False

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    # Wire format for embedding responses. langchain_openai defaults to base64, which some
    # OpenAI-compatible relays reject outright; "float" is accepted everywhere. Set to an
    # empty string to omit the parameter for relays that reject the field itself.
    openai_embedding_encoding_format: str = "float"
    openai_embedding_batch_size: int = Field(default=32, ge=1, le=2048)
    jwt_secret_key: str = "replace-this-secret-key"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expires_minutes: int = 60 * 24

    vector_backend: str = "faiss"
    milvus_uri: str | None = None
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_user: str | None = None
    milvus_password: str | None = None
    milvus_token: str | None = None
    milvus_collection: str = "chatrobot_documents"
    milvus_index_type: str = "AUTOINDEX"
    milvus_metric_type: str = "COSINE"
    milvus_consistency_level: str = "Strong"
    milvus_text_max_length: int = 65535
    milvus_path_max_length: int = 2048
    milvus_source_name_max_length: int = 512
    database_url: str | None = None
    db_auto_init: bool = True
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "chatrobot"
    postgres_password: str = "chatrobot"
    postgres_db: str = "chatrobot"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str | None = None
    celery_result_backend: str | None = None
    celery_task_always_eager: bool = False
    celery_task_ignore_result: bool = False
    celery_ingestion_queue: str = "document_ingestion"

    data_dir: Path = Path("data")
    eval_data_dir: Path = Path("data/evals")
    eval_report_dir: Path = Path("data/evals/reports")
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    faiss_index_dir: Path = Path("data/faiss_indexes")

    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 80
    # Wide recall: retrieve well beyond what the prompt will hold, then let
    # rag_context_max_chunks decide what reaches the answer model. Measured on the
    # DeepSeek eval set, widening 5 -> 20 raised evidence sufficiency 0.742 -> 0.936.
    rag_top_k: int = 20
    # Chunk budget for the answer context. Past ~12 chunks additional context added no
    # evidence coverage on the eval set while still costing tokens, so this is the knee
    # rather than an arbitrary cap. None means only the character budget applies.
    rag_context_max_chunks: int | None = 12
    rag_score_threshold: float = 0.0
    rag_use_hybrid_search: bool = True
    rag_use_rerank: bool = True
    rag_hybrid_candidate_multiplier: int = 3
    rag_hybrid_rrf_k: int = 60
    rag_keyword_score_threshold: float = 0.2
    rag_query_rewrite_enabled: bool = True
    rag_query_rewrite_history_messages: int = 6
    rag_query_rewrite_max_chars: int = 300
    # Skip the rewrite round-trip for questions that already stand on their own. Set false
    # to rewrite on every turn that has history, which is the pre-optimisation behaviour.
    rag_query_rewrite_only_when_dependent: bool = True
    # Questions shorter than this (punctuation excluded) are treated as leaning on the
    # previous turn. Raising it rewrites more often, which is the safe direction.
    rag_query_rewrite_min_self_contained_chars: int = 12
    rag_max_context_chars: int = 8000
    rag_eval_llm_judge_model: str | None = None
    # The judge may live on a different provider entirely (§7.1). Without its own endpoint
    # and key it is stuck on the answer model's provider, which also means judge runs bill
    # to that provider's account. Both fall back to the shared OPENAI_* values when unset.
    rag_eval_llm_judge_base_url: str | None = None
    rag_eval_llm_judge_api_key: str | None = None
    # Applied to a CJK bigram bag-of-words support score. UNCALIBRATED: no standardisation
    # procedure exists behind this number, so per §5.4 it must not be used as an
    # acceptance gate until one does. Named here so that is visible rather than buried.
    rag_eval_groundedness_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    rag_eval_llm_max_retries: int = Field(default=5, ge=0, le=20)
    # The judge is often a much larger model than the answer model and may queue behind a
    # relay, so it gets its own, longer budget. A single 60s limit for both left large
    # free-tier judge models timing out before they could answer at all.
    rag_eval_answer_timeout_seconds: int = Field(default=60, ge=5, le=1800)
    rag_eval_judge_timeout_seconds: int = Field(default=300, ge=5, le=1800)
    rag_eval_llm_retry_base_seconds: float = Field(default=1.0, ge=0, le=300)

    upload_max_bytes: int = 10 * 1024 * 1024
    allowed_upload_extensions: str = Field(default="pdf,docx,doc,txt")
    default_collection_name: str = "default"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    def model_post_init(self, __context: object) -> None:
        self.local_embedding_cache_dir = (PROJECT_ROOT / self.local_embedding_cache_dir).resolve()
        if self.embedding_provider == "local":
            if self.vector_backend != "milvus" or self.milvus_collection != LOCAL_COLLECTION:
                raise ValueError("Local embeddings require the dedicated 1024-dimensional Milvus collection.")
            url = urlsplit(self.local_embedding_base_url)
            if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "host.docker.internal"}
                    or url.netloc != f"{url.hostname}:{url.port}" or not url.port or url.path not in ("", "/")
                    or url.query or url.fragment):
                raise ValueError("Expected an explicit local embedding service host and port.")
            if self.local_embedding_device == "cpu" and self.local_embedding_dtype != "float32":
                raise ValueError("CPU inference requires float32.")
        elif self.milvus_collection == LOCAL_COLLECTION:
            raise ValueError("Cloud embeddings cannot access the local collection.")
        self.data_dir = (PROJECT_ROOT / self.data_dir).resolve()
        defaults = {"eval_data_dir": "evals", "raw_data_dir": "raw",
                    "processed_data_dir": "processed", "faiss_index_dir": "faiss_indexes"}
        for field, name in defaults.items():
            path = PROJECT_ROOT / getattr(self, field) if field in self.model_fields_set else self.data_dir / name
            setattr(self, field, path.resolve())
        reports = (PROJECT_ROOT / self.eval_report_dir if "eval_report_dir" in self.model_fields_set
                   else self.eval_data_dir / "reports")
        self.eval_report_dir = reports.resolve()

    @property
    def allowed_extensions(self) -> set[str]:
        return {
            extension.strip().lower()
            for extension in self.allowed_upload_extensions.split(",")
            if extension.strip()
        }

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.eval_data_dir,
            self.eval_report_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.faiss_index_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def sqlalchemy_database_uri(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            "postgresql+psycopg2://"
            f"{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def effective_celery_broker_url(self) -> str:
        return self.celery_broker_url or self.redis_url

    @property
    def effective_celery_result_backend(self) -> str:
        return self.celery_result_backend or self.redis_url

    @property
    def effective_milvus_connection_args(self) -> dict:
        if self.milvus_uri:
            args = {"uri": self.milvus_uri}
        else:
            args = {"host": self.milvus_host, "port": self.milvus_port}

        if self.milvus_token:
            args["token"] = self.milvus_token
        elif self.milvus_user and self.milvus_password:
            args["user"] = self.milvus_user
            args["password"] = self.milvus_password
        return args


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
