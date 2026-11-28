from openai import OpenAI

from app.providers.prompts import GROUNDING_SYSTEM_PROMPT


class OpenAIEmbeddingProvider:
    def __init__(self, api_key: str, model: str, batch_size: int = 64) -> None:
        self.model_name = model
        self._client = OpenAI(api_key=api_key)
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(model=self.model_name, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            embeddings.extend(item.embedding for item in ordered)
        return embeddings


class OpenAIAnswerProvider:
    def __init__(self, api_key: str, model: str, timeout: float = 60.0) -> None:
        self.model_name = model
        self._client = OpenAI(api_key=api_key, timeout=timeout)

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0,
            max_tokens=800,
            messages=[
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()
