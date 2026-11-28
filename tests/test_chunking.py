import pytest

from app.errors import InvalidDocumentError
from app.services.chunking import split_pages
from app.services.ingestion import LoadedPage


def _pages() -> list[LoadedPage]:
    return [
        LoadedPage(
            text="Retrieval augmented generation combines semantic search with language models. "
            * 8,
            page=1,
        ),
        LoadedPage(text="FAISS stores vectors for efficient similarity search. " * 5, page=2),
    ]


def test_recursive_character_splitter_preserves_metadata() -> None:
    chunks = split_pages(
        _pages(),
        document_id="doc12345",
        source="guide.txt",
        splitter="recursive_character",
        chunk_size=140,
        chunk_overlap=20,
    )

    assert len(chunks) > 2
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert all(chunk.source == "guide.txt" for chunk in chunks)
    assert all(len(chunk.text) <= 140 for chunk in chunks)
    assert all(chunk.id.startswith("doc12345:") for chunk in chunks)


def test_token_splitter_creates_overlapping_token_chunks() -> None:
    chunks = split_pages(
        [
            LoadedPage(
                text=(
                    "Retrieval augmented generation combines semantic search "
                    "with language models and source citations. "
                )
                * 20,
                page=1,
            )
        ],
        document_id="doc12345",
        source="guide.txt",
        splitter="token",
        chunk_size=120,
        chunk_overlap=20,
    )

    assert len(chunks) > 2
    assert all(chunk.splitter == "token" for chunk in chunks)
    assert all(chunk.text.strip() for chunk in chunks)


def test_splitter_rejects_invalid_overlap_and_strategy() -> None:
    with pytest.raises(InvalidDocumentError):
        split_pages(
            _pages(),
            document_id="doc12345",
            source="guide.txt",
            splitter="recursive_character",
            chunk_size=100,
            chunk_overlap=100,
        )
    with pytest.raises(InvalidDocumentError):
        split_pages(
            _pages(),
            document_id="doc12345",
            source="guide.txt",
            splitter="invalid",
            chunk_size=100,
            chunk_overlap=10,
        )


def test_splitter_returns_no_chunks_for_empty_pages() -> None:
    chunks = split_pages(
        [LoadedPage(text="", page=1)],
        document_id="doc12345",
        source="empty.txt",
        splitter="recursive_character",
        chunk_size=100,
        chunk_overlap=10,
    )
    assert chunks == []
