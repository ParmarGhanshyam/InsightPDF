from typing import Protocol


class EmbeddingProvider(Protocol):
    model_name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class AnswerProvider(Protocol):
    model_name: str

    def generate(self, prompt: str) -> str: ...
