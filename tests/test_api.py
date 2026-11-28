import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app

DOCUMENT = (
    "Retrieval augmented generation is a method that combines semantic retrieval "
    "with language model generation. It grounds answers in source documents and "
    "reduces hallucination. FAISS provides efficient vector similarity search. "
    "Citations help users verify the answer. "
) * 5


def _upload(client: TestClient, content: bytes = DOCUMENT.encode(), **form):
    return client.post(
        "/api/documents",
        files={"file": ("rag-guide.txt", content, "text/plain")},
        data={"splitter": "recursive_character", "chunk_size": 220, "chunk_overlap": 30, **form},
    )


def test_health_and_browser_home(client: TestClient) -> None:
    health = client.get("/health")
    home = client.get("/")

    assert health.status_code == 200
    assert health.json()["mode"] == "demo"
    assert health.json()["indexed_documents"] == 0
    assert home.status_code == 200
    assert "Document Q&A" in home.text
    assert client.get("/docs").status_code == 200


def test_complete_document_workflow(client: TestClient) -> None:
    upload = _upload(client)
    assert upload.status_code == 201
    metadata = upload.json()
    document_id = metadata["id"]
    assert metadata["chunk_count"] > 1
    assert metadata["embedding_dimensions"] == 256

    listed = client.get("/api/documents")
    assert listed.status_code == 200
    assert listed.json()["documents"][0]["id"] == document_id
    assert client.get(f"/api/documents/{document_id}").json()["filename"] == "rag-guide.txt"

    search = client.post(
        "/api/search",
        json={"document_id": document_id, "query": "semantic retrieval", "top_k": 2},
    )
    assert search.status_code == 200
    assert len(search.json()["matches"]) == 2

    answer = client.post(
        "/api/ask",
        json={
            "document_id": document_id,
            "question": "How does retrieval augmented generation reduce hallucination?",
            "top_k": 2,
        },
    )
    assert answer.status_code == 200
    payload = answer.json()
    assert payload["had_context"] is True
    assert payload["mode"] == "demo"
    assert "Demo mode extract" in payload["answer"]
    assert payload["citations"][0]["source"] == "rag-guide.txt"
    assert payload["matches"]

    duplicate = _upload(client)
    assert duplicate.status_code == 409

    deleted = client.delete(f"/api/documents/{document_id}")
    assert deleted.status_code == 204
    assert client.get(f"/api/documents/{document_id}").status_code == 404


def test_upload_validation_errors(client: TestClient) -> None:
    unsupported = client.post(
        "/api/documents",
        files={"file": ("archive.zip", b"not supported", "application/zip")},
    )
    assert unsupported.status_code == 415

    empty = _upload(client, content=b"")
    assert empty.status_code == 400

    invalid_overlap = _upload(client, chunk_size=120, chunk_overlap=120)
    assert invalid_overlap.status_code == 400

    too_large = _upload(client, content=b"a" * (1024 * 1024 + 1))
    assert too_large.status_code == 413


def test_missing_document_returns_structured_error(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={"document_id": "missing1", "question": "Where is the answer?", "top_k": 1},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "The requested document was not found."


def test_question_validation_rejects_blank_input(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={"document_id": "doc12345", "question": "   ", "top_k": 1},
    )
    assert response.status_code == 422


def test_indexes_survive_application_restart(settings) -> None:
    with TestClient(create_app(settings=settings)) as first_client:
        document_id = _upload(first_client).json()["id"]

    with TestClient(create_app(settings=settings)) as second_client:
        response = second_client.get(f"/api/documents/{document_id}")
        assert response.status_code == 200
        assert second_client.get("/health").json()["indexed_documents"] == 1


def test_openai_mode_requires_api_key() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_mode="openai", openai_api_key="")
