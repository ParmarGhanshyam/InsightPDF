from typing import Literal

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

from app.errors import InvalidDocumentError
from app.schemas import ChunkRecord
from app.services.ingestion import LoadedPage

SplitterName = Literal["recursive_character", "token"]


def split_pages(
    pages: list[LoadedPage],
    *,
    document_id: str,
    source: str,
    splitter: SplitterName,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkRecord]:
    if chunk_size < 100:
        raise InvalidDocumentError("chunk_size must be at least 100.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise InvalidDocumentError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )
    if splitter not in {"recursive_character", "token"}:
        raise InvalidDocumentError("splitter must be recursive_character or token.")

    documents = [
        Document(
            page_content=page.text,
            metadata={"source": source, "page": page.page, "splitter": splitter},
        )
        for page in pages
    ]
    if splitter == "recursive_character":
        splitter_instance = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    else:
        splitter_instance = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name="cl100k_base",
        )

    chunks: list[ChunkRecord] = []
    for document in splitter_instance.split_documents(documents):
        text = document.page_content.strip()
        if not text:
            continue
        metadata = document.metadata
        chunk_index = len(chunks)
        chunks.append(
            ChunkRecord(
                id=f"{document_id}:{chunk_index}",
                document_id=document_id,
                text=text,
                source=metadata["source"],
                page=metadata.get("page"),
                chunk_index=chunk_index,
                splitter=metadata["splitter"],
            )
        )
    return chunks
