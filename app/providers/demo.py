import hashlib
import math
import re


class DemoEmbeddingProvider:
    """Deterministic hashed embeddings for offline demos and tests."""

    model_name = "demo-hashed-embedding-v1"

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 32:
            raise ValueError("Embedding dimensions must be at least 32.")
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[index] += sign

            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class DemoAnswerProvider:
    """Return a transparent extract instead of pretending to be an LLM."""

    model_name = "demo-extractive-answer-v1"

    def generate(self, prompt: str) -> str:
        passages = re.findall(
            r"(?ms)^\[(\d+)\][^\n]*\n(.*?)(?=^\[\d+\][^\n]*\n|\n\nAnswer the question|\Z)",
            prompt,
        )
        for citation, passage in passages:
            cleaned = " ".join(passage.split())
            if cleaned:
                excerpt = cleaned[:700]
                if len(cleaned) > 700:
                    excerpt += "..."
                return (
                    f"Demo mode extract (not an LLM-generated answer):\n\n{excerpt}\n\n[{citation}]"
                )
        return "I could not find a relevant passage in the provided context."
