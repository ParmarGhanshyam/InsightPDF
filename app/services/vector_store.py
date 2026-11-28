import json
import logging
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np

from app.errors import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    IndexCorruptError,
    ProviderError,
)
from app.providers.base import EmbeddingProvider
from app.schemas import ChunkRecord, DocumentMetadata, SearchMatch

logger = logging.getLogger(__name__)


@dataclass
class StoredDocument:
    metadata: DocumentMetadata
    index: faiss.Index
    chunks: list[ChunkRecord]


class VectorStore:
    def __init__(self, data_dir: Path, embedding_provider: EmbeddingProvider) -> None:
        self.indexes_dir = data_dir / "indexes"
        self.indexes_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider
        self._documents: dict[str, StoredDocument] = {}

    def load_all(self) -> None:
        self._documents.clear()
        for directory in sorted(self.indexes_dir.iterdir()):
            if not directory.is_dir() or directory.name.startswith("."):
                continue
            try:
                metadata = DocumentMetadata.model_validate_json(
                    (directory / "manifest.json").read_text(encoding="utf-8")
                )
                if metadata.embedding_model != self.embedding_provider.model_name:
                    logger.warning("Skipping index %s built with a different model.", metadata.id)
                    continue
                chunks = [
                    ChunkRecord.model_validate(item)
                    for item in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
                ]
                index = faiss.read_index(str(directory / "index.faiss"))
                if index.d != metadata.embedding_dimensions or index.ntotal != len(chunks):
                    raise IndexCorruptError(
                        "Index dimensions or chunk count do not match metadata."
                    )
                self._documents[metadata.id] = StoredDocument(metadata, index, chunks)
            except Exception as exc:
                logger.warning("Could not load index %s: %s", directory.name, exc)

    def list_documents(self) -> list[DocumentMetadata]:
        return sorted(
            (document.metadata for document in self._documents.values()),
            key=lambda metadata: metadata.created_at,
            reverse=True,
        )

    def get_document(self, document_id: str) -> DocumentMetadata:
        try:
            return self._documents[document_id].metadata
        except KeyError as exc:
            raise DocumentNotFoundError("The requested document was not found.") from exc

    def find_duplicate(self, content_hash: str) -> DocumentMetadata | None:
        for metadata in self.list_documents():
            if metadata.content_hash == content_hash:
                return metadata
        return None

    def add(
        self,
        *,
        document_id: str,
        filename: str,
        content_type: str,
        content_hash: str,
        page_count: int,
        splitter: str,
        chunk_size: int,
        chunk_overlap: int,
        chunks: list[ChunkRecord],
    ) -> DocumentMetadata:
        if document_id in self._documents:
            raise DuplicateDocumentError("A document with this ID already exists.")
        if not chunks:
            raise IndexCorruptError("Cannot index a document without chunks.")

        vectors = self._embed([chunk.text for chunk in chunks])
        metadata = DocumentMetadata(
            id=document_id,
            filename=filename,
            content_type=content_type,
            content_hash=content_hash,
            created_at=datetime.now(UTC),
            page_count=page_count,
            chunk_count=len(chunks),
            splitter=splitter,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=self.embedding_provider.model_name,
            embedding_dimensions=vectors.shape[1],
        )
        index = faiss.IndexFlatIP(metadata.embedding_dimensions)
        index.add(vectors)

        target = self.indexes_dir / document_id
        if target.exists():
            raise DuplicateDocumentError("A document with this ID already exists.")
        staging = self.indexes_dir / f".{document_id}.{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            (staging / "manifest.json").write_text(
                metadata.model_dump_json(indent=2), encoding="utf-8"
            )
            (staging / "chunks.json").write_text(
                json.dumps([chunk.model_dump(mode="json") for chunk in chunks], indent=2),
                encoding="utf-8",
            )
            faiss.write_index(index, str(staging / "index.faiss"))
            staging.rename(target)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

        self._documents[document_id] = StoredDocument(metadata, index, chunks)
        return metadata

    def delete(self, document_id: str) -> None:
        try:
            document = self._documents[document_id]
        except KeyError as exc:
            raise DocumentNotFoundError("The requested document was not found.") from exc
        directory = self.indexes_dir / document_id
        if directory.exists():
            shutil.rmtree(directory)
        del self._documents[document_id]
        logger.info("Deleted document %s (%s).", document.metadata.id, document.metadata.filename)

    def search(self, document_id: str, query: str, top_k: int) -> list[SearchMatch]:
        document = self._documents.get(document_id)
        if document is None:
            raise DocumentNotFoundError("The requested document was not found.")
        if not query.strip():
            return []

        query_vector = self._embed([query])
        scores, positions = document.index.search(query_vector, min(top_k, document.index.ntotal))
        matches: list[SearchMatch] = []
        for position, score in zip(positions[0], scores[0], strict=True):
            if position < 0:
                continue
            chunk = document.chunks[int(position)]
            matches.append(SearchMatch(chunk=chunk, score=float(np.clip(score, -1.0, 1.0))))
        return matches

    def _embed(self, texts: list[str]) -> np.ndarray:
        try:
            embeddings = self.embedding_provider.embed(texts)
        except Exception as exc:
            raise ProviderError("The embedding provider could not process the request.") from exc
        if len(embeddings) != len(texts):
            raise ProviderError("The embedding provider returned an unexpected number of vectors.")
        try:
            vectors = np.asarray(embeddings, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ProviderError("The embedding provider returned invalid vectors.") from exc
        if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
            raise ProviderError("The embedding provider returned invalid vectors.")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        return vectors
