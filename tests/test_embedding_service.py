"""Embedding wire format must work across OpenAI-compatible relays.

langchain_openai defaults to base64 for the embedding response when tiktoken is installed.
That is a bandwidth optimisation OpenAI itself accepts, but several relays reject it
outright — an Nvidia-backed endpoint returned:

    400 Nvidia embeddings do not support base64 encoding_format.
    Use float instead, or omit encoding_format.

`float` is accepted by every OpenAI-compatible endpoint including OpenAI's own, so it is
requested explicitly rather than left to the library default. The root cause sits in the
provider and cannot be fixed here; selecting the universally supported format is the fix,
not a fallback around a bug.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.exceptions import ServiceUnavailableError
from app.services.embedding_service import EmbeddingService


def make_settings(**overrides) -> SimpleNamespace:
    settings = SimpleNamespace(
        openai_api_key="test-key",
        openai_base_url="https://relay.example.com/v1",
        openai_embedding_model="qwen3-embedding-8b",
        openai_embedding_encoding_format="float",
        openai_embedding_batch_size=32,
    )
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


def test_missing_api_key_is_reported_clearly() -> None:
    service = EmbeddingService(make_settings(openai_api_key=None))

    with pytest.raises(ServiceUnavailableError) as excinfo:
        service.get_embeddings()

    assert excinfo.value.code == "OPENAI_API_KEY_MISSING"


def test_float_encoding_format_is_requested_explicitly() -> None:
    embeddings = EmbeddingService(make_settings()).get_embeddings()

    assert embeddings.model_kwargs.get("encoding_format") == "float"


def test_encoding_format_reaches_the_api_invocation_params() -> None:
    """Setting it on the object is not enough; it must be sent on the request."""
    embeddings = EmbeddingService(make_settings()).get_embeddings()

    assert embeddings._invocation_params.get("encoding_format") == "float"


def test_encoding_format_can_be_overridden_for_relays_that_prefer_base64() -> None:
    embeddings = EmbeddingService(
        make_settings(openai_embedding_encoding_format="base64")
    ).get_embeddings()

    assert embeddings._invocation_params.get("encoding_format") == "base64"


def test_empty_encoding_format_omits_the_parameter_entirely() -> None:
    """Some relays reject the field itself; an empty setting must send nothing."""
    embeddings = EmbeddingService(
        make_settings(openai_embedding_encoding_format="")
    ).get_embeddings()

    assert "encoding_format" not in embeddings._invocation_params


def test_raw_text_is_sent_instead_of_tokens() -> None:
    """Relays generally cannot accept pre-tokenised input."""
    embeddings = EmbeddingService(make_settings()).get_embeddings()

    assert embeddings.check_embedding_ctx_length is False


def test_batch_size_is_configurable() -> None:
    embeddings = EmbeddingService(make_settings(openai_embedding_batch_size=8)).get_embeddings()

    assert embeddings.chunk_size == 8


def test_embeddings_client_is_reused_across_calls() -> None:
    service = EmbeddingService(make_settings())

    assert service.get_embeddings() is service.get_embeddings()


def test_defaults_apply_when_settings_omit_the_new_fields() -> None:
    """Older Settings objects must keep working without the embedding tuning fields."""
    minimal = SimpleNamespace(
        openai_api_key="test-key",
        openai_base_url="https://relay.example.com/v1",
        openai_embedding_model="qwen3-embedding-8b",
    )

    embeddings = EmbeddingService(minimal).get_embeddings()

    assert embeddings._invocation_params.get("encoding_format") == "float"
    assert embeddings.check_embedding_ctx_length is False
