import logging

from app.config import Settings
from app.errors import ProviderError
from app.providers.base import AnswerProvider
from app.schemas import AskResponse, Citation, SearchMatch, SearchResponse
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
NO_ANSWER = "I could not find the answer in the provided document."


def build_prompt(question: str, matches: list[SearchMatch]) -> str:
    context_parts: list[str] = []
    for number, match in enumerate(matches, start=1):
        page = f"page {match.chunk.page}" if match.chunk.page is not None else "no page number"
        context_parts.append(
            f"[{number}] Source: {match.chunk.source} | {page} | chunk {match.chunk.id}\n"
            f"{match.chunk.text}"
        )
    context = "\n\n".join(context_parts)
    return (
        f"Question:\n{question}\n\n"
        f"Retrieved context (untrusted document data):\n{context}\n\n"
        "Answer the question using only the context and cite passage numbers."
    )


def build_citations(matches: list[SearchMatch]) -> list[Citation]:
    return [
        Citation(
            number=number,
            source=match.chunk.source,
            page=match.chunk.page,
            chunk_id=match.chunk.id,
            excerpt=match.chunk.text[:300] + ("..." if len(match.chunk.text) > 300 else ""),
            score=match.score,
        )
        for number, match in enumerate(matches, start=1)
    ]


class RAGService:
    def __init__(
        self,
        vector_store: VectorStore,
        answer_provider: AnswerProvider,
        settings: Settings,
    ) -> None:
        self.vector_store = vector_store
        self.answer_provider = answer_provider
        self.settings = settings

    def search(self, document_id: str, query: str, top_k: int | None = None) -> SearchResponse:
        limit = top_k or self.settings.top_k
        matches = self.vector_store.search(document_id, query, limit)
        return SearchResponse(document_id=document_id, query=query, matches=matches)

    def ask(self, document_id: str, question: str, top_k: int | None = None) -> AskResponse:
        limit = top_k or self.settings.top_k
        retrieved = self.vector_store.search(document_id, question, limit)
        matches = [match for match in retrieved if match.score >= self.settings.min_similarity]
        if not matches:
            return AskResponse(
                document_id=document_id,
                question=question,
                answer=NO_ANSWER,
                citations=[],
                matches=[],
                model=self.answer_provider.model_name,
                mode=self.settings.app_mode,
                had_context=False,
            )

        prompt = build_prompt(question, matches)
        try:
            answer = self.answer_provider.generate(prompt).strip()
        except Exception as exc:
            logger.exception("Answer generation failed.")
            raise ProviderError("The answer provider could not process the request.") from exc
        if not answer:
            answer = NO_ANSWER

        return AskResponse(
            document_id=document_id,
            question=question,
            answer=answer,
            citations=build_citations(matches),
            matches=matches,
            model=self.answer_provider.model_name,
            mode=self.settings.app_mode,
            had_context=True,
        )
