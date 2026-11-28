import pytest

from app.errors import DocumentNotFoundError, DuplicateDocumentError, ProviderError
from app.providers.demo import DemoEmbeddingProvider
from app.schemas import ChunkRecord
from app.services.vector_store import VectorStore


def _chunks(document_id: str) -> list[ChunkRecord]:
    return [
        ChunkRecord(
            id=f"{document_id}:0",
            document_id=document_id,
            text="Python and semantic retrieval improve document search.",
            source="ai.txt",
            page=1,
            chunk_index=0,
            splitter="recursive_character",
        ),
        ChunkRecord(
            id=f"{document_id}:1",
            document_id=document_id,
            text="Cooking recipes require fresh vegetables and careful seasoning.",
            source="ai.txt",
            page=2,
            chunk_index=1,
            splitter="recursive_character",
        ),
    ]


def _add(store: VectorStore, document_id: str = "doc12345") -> None:
    store.add(
        document_id=document_id,
        filename="ai.txt",
        content_type="text/plain",
        content_hash="a" * 64,
        page_count=2,
        splitter="recursive_character",
        chunk_size=240,
        chunk_overlap=30,
        chunks=_chunks(document_id),
    )


def test_vector_store_ranks_by_cosine_similarity(tmp_path) -> None:
    provider = DemoEmbeddingProvider()
    store = VectorStore(tmp_path, provider)
    _add(store)

    matches = store.search("doc12345", "Python semantic retrieval document search", top_k=2)

    assert len(matches) == 2
    assert matches[0].chunk.chunk_index == 0
    assert matches[0].score > matches[1].score
    assert -1.0 <= matches[0].score <= 1.0


def test_vector_store_persists_and_reloads_indexes(tmp_path) -> None:
    provider = DemoEmbeddingProvider()
    first_store = VectorStore(tmp_path, provider)
    _add(first_store)

    second_store = VectorStore(tmp_path, DemoEmbeddingProvider())
    second_store.load_all()

    assert len(second_store.list_documents()) == 1
    assert second_store.get_document("doc12345").embedding_dimensions == 256
    assert second_store.search("doc12345", "Python retrieval", top_k=1)[0].chunk.chunk_index == 0


def test_vector_store_detects_duplicates_and_missing_documents(tmp_path) -> None:
    store = VectorStore(tmp_path, DemoEmbeddingProvider())
    _add(store)

    assert store.find_duplicate("a" * 64) is not None
    with pytest.raises(DuplicateDocumentError):
        _add(store)
    with pytest.raises(DocumentNotFoundError):
        store.search("missing1", "query", top_k=1)
    with pytest.raises(DocumentNotFoundError):
        store.delete("missing1")


def test_vector_store_deletes_persisted_document(tmp_path) -> None:
    store = VectorStore(tmp_path, DemoEmbeddingProvider())
    _add(store)

    store.delete("doc12345")

    assert store.list_documents() == []
    assert not (tmp_path / "indexes" / "doc12345").exists()


def test_vector_store_rejects_invalid_provider_vectors(tmp_path) -> None:
    class InvalidProvider:
        model_name = "invalid"

        def embed(self, texts):
            return [[float("nan")] * 256 for _ in texts]

    store = VectorStore(tmp_path, InvalidProvider())
    with pytest.raises(ProviderError):
        _add(store)
