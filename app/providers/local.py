import threading
from pathlib import Path


class LocalEmbeddingProvider:
    """Lazy local embeddings backed by FastEmbed and ONNX Runtime."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.model_name = f"local:{model_name}"
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._cache_dir.mkdir(parents=True, exist_ok=True)
                    self._model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=str(self._cache_dir),
                    )
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._get_model().embed(texts, batch_size=32)
        return [vector.astype(float).tolist() for vector in embeddings]
