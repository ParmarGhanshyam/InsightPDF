"""Model provider implementations and factory helpers."""

from app.config import Settings
from app.providers.base import AnswerProvider, EmbeddingProvider
from app.providers.demo import DemoAnswerProvider, DemoEmbeddingProvider
from app.providers.groq import GroqAnswerProvider
from app.providers.local import LocalEmbeddingProvider
from app.providers.openai import OpenAIAnswerProvider, OpenAIEmbeddingProvider


def create_providers(settings: Settings) -> tuple[EmbeddingProvider, AnswerProvider]:
    if settings.app_mode == "demo":
        return DemoEmbeddingProvider(), DemoAnswerProvider()
    if settings.app_mode == "groq":
        return (
            LocalEmbeddingProvider(
                settings.local_embedding_model,
                settings.local_model_cache,
            ),
            GroqAnswerProvider(
                settings.groq_api_key or "",
                settings.groq_model,
                timeout=settings.openai_timeout,
            ),
        )
    return (
        OpenAIEmbeddingProvider(settings.openai_api_key or "", settings.embedding_model),
        OpenAIAnswerProvider(
            settings.openai_api_key or "",
            settings.answer_model,
            timeout=settings.openai_timeout,
        ),
    )
