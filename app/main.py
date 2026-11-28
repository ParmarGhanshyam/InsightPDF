import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.api import router
from app.config import Settings
from app.errors import ApplicationError
from app.providers import create_providers
from app.providers.base import AnswerProvider, EmbeddingProvider
from app.schemas import ErrorResponse
from app.services.rag import RAGService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    answer_provider: AnswerProvider | None = None,
) -> FastAPI:
    resolved_settings = settings or Settings()
    if embedding_provider is None or answer_provider is None:
        created_embedding_provider, created_answer_provider = create_providers(resolved_settings)
        embedding_provider = embedding_provider or created_embedding_provider
        answer_provider = answer_provider or created_answer_provider
    vector_store = VectorStore(resolved_settings.data_dir, embedding_provider)
    rag_service = RAGService(vector_store, answer_provider, resolved_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        await run_in_threadpool(vector_store.load_all)
        logger.info(
            "Started RAG API in %s mode with %d indexed documents.",
            resolved_settings.app_mode,
            len(vector_store.list_documents()),
        )
        yield

    application = FastAPI(
        title="End-to-End RAG Document Q&A API",
        description=(
            "Upload documents, inspect semantic retrieval, and generate grounded "
            "answers with source citations."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.embedding_provider = embedding_provider
    application.state.answer_provider = answer_provider
    application.state.vector_store = vector_store
    application.state.rag_service = rag_service
    application.include_router(router)
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.exception_handler(ApplicationError)
    async def handle_application_error(request: Request, exc: ApplicationError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=exc.message).model_dump(),
        )

    @application.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return application


app = create_app()
