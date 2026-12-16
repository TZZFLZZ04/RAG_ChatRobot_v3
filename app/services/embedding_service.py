from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError

# langchain_openai asks for base64 embeddings when tiktoken is installed. OpenAI accepts
# that, but several OpenAI-compatible relays reject it with a hard 400 (an Nvidia-backed
# endpoint: "Nvidia embeddings do not support base64 encoding_format. Use float instead").
# `float` is accepted everywhere including OpenAI, so it is requested explicitly rather
# than left to the library default.
DEFAULT_EMBEDDING_ENCODING_FORMAT = "float"
DEFAULT_EMBEDDING_BATCH_SIZE = 32


class EmbeddingService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._embeddings = None

    def get_embeddings(self) -> OpenAIEmbeddings:
        if self._embeddings is None:
            if getattr(self.settings, "embedding_provider", "cloud") == "local":
                from app.services.local_embedding import LocalEmbeddings

                self._embeddings = LocalEmbeddings(self.settings)
                return self._embeddings
            if not self.settings.openai_api_key:
                raise ServiceUnavailableError(
                    code="OPENAI_API_KEY_MISSING",
                    message="OPENAI_API_KEY is required for embeddings.",
                )

            model_kwargs: dict[str, str] = {}
            encoding_format = getattr(
                self.settings,
                "openai_embedding_encoding_format",
                DEFAULT_EMBEDDING_ENCODING_FORMAT,
            )
            if encoding_format is None:
                encoding_format = DEFAULT_EMBEDDING_ENCODING_FORMAT
            # An empty value means "send no encoding_format at all", for relays that
            # reject the field itself rather than a particular value.
            if encoding_format:
                model_kwargs["encoding_format"] = encoding_format

            self._embeddings = OpenAIEmbeddings(
                model=self.settings.openai_embedding_model,
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url,
                # Relays generally cannot accept pre-tokenised input, so send raw text.
                check_embedding_ctx_length=False,
                chunk_size=getattr(
                    self.settings,
                    "openai_embedding_batch_size",
                    DEFAULT_EMBEDDING_BATCH_SIZE,
                )
                or DEFAULT_EMBEDDING_BATCH_SIZE,
                model_kwargs=model_kwargs,
            )

        return self._embeddings
