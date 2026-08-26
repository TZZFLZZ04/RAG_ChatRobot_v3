from __future__ import annotations

from contextlib import nullcontext
import logging
import os
from typing import Any

from fastapi import FastAPI

from app.core.config import Settings
from app.db.session import get_engine

logger = logging.getLogger("app.observability")
_provider_initialized = False
_fastapi_instrumented = False
_sqlalchemy_instrumented = False
_celery_instrumented = False

# Every variable langchain/langsmith reads to decide whether to upload traces. Kept as one
# list because checking only LANGCHAIN_TRACING_V2 would leave the newer LANGSMITH_TRACING
# spelling live, and either one alone is enough to start shipping data.
_LANGSMITH_TRACING_ENV_VARS = (
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
)


def _invalidate_langsmith_env_cache() -> None:
    """Drop langsmith's memoised environment reads.

    ``langsmith.utils.get_env_var`` is ``lru_cache``d, and both langsmith and langchain_core
    gate tracing through it. So a single read before this guard runs would pin the old value
    for the process lifetime and the override would be silently ineffective — the failure mode
    is a guard that looks like it works and does nothing.
    """
    try:
        from langsmith import utils as langsmith_utils
    except ImportError:  # pragma: no cover - langsmith is an optional runtime dependency
        return
    for attribute in ("get_env_var", "get_tracer_project", "is_tracing_enabled"):
        candidate = getattr(langsmith_utils, attribute, None)
        cache_clear = getattr(candidate, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()


def enforce_langsmith_tracing_policy(settings: Settings) -> list[str]:
    """Make "no cloud tracing" an explicit act rather than an assumption.

    langchain turns its tracer on from the ambient environment alone. Nothing in this
    codebase asks for that, so an inherited shell variable or a CI default is enough to send
    user queries, generated answers and retrieved source text to a third party with no code
    change and no log line. The corpus here is private, and §9.7 requires that upload be an
    authorised decision — so while the flag is off, the variables are cleared rather than
    trusted to be absent.

    Returns the names that were actually cleared, so the caller can report them: finding one
    set means something in the environment intended to enable uploads.
    """
    if settings.langsmith_tracing_enabled:
        logger.info(
            "langsmith_tracing_enabled",
            extra={
                "extra_fields": {
                    "event": "langsmith.tracing.enabled",
                    "detail": "cloud tracing was explicitly enabled by configuration",
                }
            },
        )
        return []

    # Broader than langsmith's own test, which enables tracing only on exactly "true". A
    # value of "1" or "yes" would not switch it on today, but it plainly expresses intent to
    # upload, and matching only "true" would leave that intent one library change away from
    # taking effect.
    cleared = [
        name
        for name in _LANGSMITH_TRACING_ENV_VARS
        if str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}
    ]
    for name in cleared:
        os.environ[name] = "false"

    if cleared:
        _invalidate_langsmith_env_cache()
        # Warning, not debug: the environment asked for uploads and was overridden. Silence
        # here would hide a real disagreement between the environment and the config.
        logger.warning(
            "langsmith_tracing_force_disabled",
            extra={
                "extra_fields": {
                    "event": "langsmith.tracing.force_disabled",
                    "cleared_env_vars": cleared,
                    "detail": (
                        "langsmith_tracing_enabled is false, so these tracing variables "
                        "were overridden to prevent uploading prompts and source text"
                    ),
                }
            },
        )
    return cleared


def traced_span(name: str, *, enabled: bool):
    if not enabled:
        return nullcontext()

    try:
        from opentelemetry import trace
    except ImportError:  # pragma: no cover - tracing dependencies are optional at runtime
        return nullcontext()
    return trace.get_tracer("app.rag").start_as_current_span(name)


def initialize_tracing(
    *,
    settings: Settings,
    app: FastAPI | None = None,
    celery_app: Any | None = None,
) -> None:
    # Runs before the OTel early-return below: the two are unrelated. OTel spans stay local,
    # while LangSmith uploads leave the machine, so disabling local tracing must not leave
    # cloud uploads live.
    enforce_langsmith_tracing_policy(settings)

    if not settings.observability_tracing_enabled:
        return

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.celery import CeleryInstrumentor
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        logger.warning(
            "tracing_disabled_missing_dependencies",
            extra={
                "extra_fields": {
                    "event": "tracing.disabled",
                    "reason": "missing_dependencies",
                    "detail": str(exc),
                }
            },
        )
        return

    global _provider_initialized, _fastapi_instrumented, _sqlalchemy_instrumented, _celery_instrumented

    if not _provider_initialized:
        resource = Resource.create(
            {
                "service.name": settings.observability_service_name or settings.app_name,
                "deployment.environment": settings.app_env,
            }
        )
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(endpoint=settings.observability_otlp_endpoint),
            )
        )
        trace.set_tracer_provider(provider)
        _provider_initialized = True
        logger.info(
            "tracing_initialized",
            extra={
                "extra_fields": {
                    "event": "tracing.initialized",
                    "otlp_endpoint": settings.observability_otlp_endpoint,
                }
            },
        )

    if app is not None and not _fastapi_instrumented:
        FastAPIInstrumentor.instrument_app(app)
        _fastapi_instrumented = True

    if not _sqlalchemy_instrumented:
        SQLAlchemyInstrumentor().instrument(engine=get_engine())
        _sqlalchemy_instrumented = True

    if celery_app is not None and not _celery_instrumented:
        CeleryInstrumentor().instrument()
        _celery_instrumented = True
