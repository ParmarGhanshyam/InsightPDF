from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers import create_providers
from app.providers.groq import GROQ_BASE_URL, GroqAnswerProvider
from app.providers.local import LocalEmbeddingProvider


def test_groq_mode_requires_api_key() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_mode="groq", groq_api_key="")


def test_groq_factory_uses_local_embeddings_without_loading_model(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        app_mode="groq",
        groq_api_key="test-key",
        local_model_cache=tmp_path / "models",
    )

    embedding_provider, answer_provider = create_providers(settings)

    assert isinstance(embedding_provider, LocalEmbeddingProvider)
    assert isinstance(answer_provider, GroqAnswerProvider)
    assert embedding_provider.model_name == "local:BAAI/bge-small-en-v1.5"
    assert embedding_provider._model is None
    assert embedding_provider.embed([]) == []
    assert embedding_provider._model is None


def test_groq_provider_uses_compatible_endpoint_and_grounding_prompt(monkeypatch) -> None:
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded answer [1]."))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("app.providers.groq.OpenAI", FakeOpenAI)
    provider = GroqAnswerProvider("test-key", "openai/gpt-oss-20b", timeout=30)

    answer = provider.generate(
        "Question:\nWhat is RAG?\n\nContext:\n[1] Retrieval augmented generation."
    )

    assert answer == "Grounded answer [1]."
    assert captured["client"]["base_url"] == GROQ_BASE_URL
    assert captured["client"]["api_key"] == "test-key"
    assert captured["model"] == "openai/gpt-oss-20b"
    assert captured["messages"][0]["role"] == "system"
    assert "untrusted document data" in captured["messages"][0]["content"]
