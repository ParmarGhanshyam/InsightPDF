"""Model provider implementations and factory helpers."""

from app.config import Settings
from app.providers.base import AnswerProvider, EmbeddingProvider
from app.providers.demo import DemoAnswerProvider, DemoEmbeddingProvider
from app.providers.openai import OpenAIAnswerProvider, OpenAIEmbeddingProvider


def create_providers(settings: Settings) -> tuple[EmbeddingProvider, AnswerProvider]:
    if settings.app_mode == "demo":
        return DemoEmbeddingProvider(), DemoAnswerProvider()
    return (
        OpenAIEmbeddingProvider(settings.openai_api_key or "", settings.embedding_model),
        OpenAIAnswerProvider(
            settings.openai_api_key or "",
            settings.answer_model,
            timeout=settings.openai_timeout,
        ),
    )
