import hashlib
import tempfile
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Request, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from app.errors import (
    DuplicateDocumentError,
    InvalidDocumentError,
    PayloadTooLargeError,
    UnsupportedDocumentError,
)
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentListResponse,
    DocumentMetadata,
    HealthResponse,
    SearchRequest,
    SearchResponse,
)
from app.services.chunking import SplitterName, split_pages
from app.services.ingestion import load_document, validate_document_name

router = APIRouter(tags=["RAG"])
SUPPORTED_MIME_TYPES = {
    ".pdf": {"application/pdf", "application/octet-stream"},
    ".txt": {"text/plain", "application/octet-stream"},
    ".md": {"text/markdown", "text/x-markdown", "application/octet-stream"},
}


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = request.app.state
    return HealthResponse(
        status="ok",
        mode=state.settings.app_mode,
        embedding_model=state.embedding_provider.model_name,
        answer_model=state.answer_provider.model_name,
        indexed_documents=len(state.vector_store.list_documents()),
    )


@router.post("/api/documents", response_model=DocumentMetadata, status_code=201)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    splitter: Annotated[SplitterName, Form()] = "recursive_character",
    chunk_size: Annotated[int | None, Form(ge=100, le=8000)] = None,
    chunk_overlap: Annotated[int | None, Form(ge=0, le=4000)] = None,
) -> DocumentMetadata:
    state = request.app.state
    settings = state.settings
    filename = validate_document_name(file.filename or "")
    suffix = Path(filename).suffix.lower()
    content_type = file.content_type or "application/octet-stream"
    if content_type not in SUPPORTED_MIME_TYPES[suffix]:
        raise UnsupportedDocumentError("The uploaded file's content type is not supported.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    contents = bytearray()
    while chunk := await file.read(1024 * 1024):
        if len(contents) + len(chunk) > max_bytes:
            raise PayloadTooLargeError(f"The upload exceeds the {settings.max_upload_mb} MB limit.")
        contents.extend(chunk)
    if not contents:
        raise InvalidDocumentError("The uploaded file is empty.")

    content_hash = hashlib.sha256(contents).hexdigest()
    duplicate = await run_in_threadpool(state.vector_store.find_duplicate, content_hash)
    if duplicate is not None:
        raise DuplicateDocumentError(f"This document is already indexed as '{duplicate.filename}'.")

    selected_chunk_size = chunk_size or settings.chunk_size
    selected_chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if selected_chunk_overlap >= selected_chunk_size:
        raise InvalidDocumentError("chunk_overlap must be smaller than chunk_size.")

    document_id = uuid.uuid4().hex
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(contents)
            temporary_path = Path(temporary.name)
        pages = await run_in_threadpool(load_document, temporary_path, filename)
        chunks = await run_in_threadpool(
            split_pages,
            pages,
            document_id=document_id,
            source=filename,
            splitter=splitter,
            chunk_size=selected_chunk_size,
            chunk_overlap=selected_chunk_overlap,
        )
        return await run_in_threadpool(
            state.vector_store.add,
            document_id=document_id,
            filename=filename,
            content_type=content_type,
            content_hash=content_hash,
            page_count=len(pages),
            splitter=splitter,
            chunk_size=selected_chunk_size,
            chunk_overlap=selected_chunk_overlap,
            chunks=chunks,
        )
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@router.get("/api/documents", response_model=DocumentListResponse)
def list_documents(request: Request) -> DocumentListResponse:
    return DocumentListResponse(documents=request.app.state.vector_store.list_documents())


@router.get("/api/documents/{document_id}", response_model=DocumentMetadata)
def get_document(document_id: str, request: Request) -> DocumentMetadata:
    return request.app.state.vector_store.get_document(document_id)


@router.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: str, request: Request) -> Response:
    request.app.state.vector_store.delete(document_id)
    return Response(status_code=204)


@router.post("/api/search", response_model=SearchResponse)
def search_documents(payload: SearchRequest, request: Request) -> SearchResponse:
    return request.app.state.rag_service.search(
        payload.document_id,
        payload.query,
        payload.top_k,
    )


@router.post("/api/ask", response_model=AskResponse)
def ask_document(payload: AskRequest, request: Request) -> AskResponse:
    return request.app.state.rag_service.ask(
        payload.document_id,
        payload.question,
        payload.top_k,
    )
