import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        app_mode="demo",
        data_dir=tmp_path / "data",
        chunk_size=240,
        chunk_overlap=30,
        top_k=3,
        min_similarity=0.15,
        max_upload_mb=1,
    )


@pytest.fixture
def app(settings):
    return create_app(settings=settings)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client
