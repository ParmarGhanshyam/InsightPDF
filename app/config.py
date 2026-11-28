from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    app_mode: Literal["demo", "openai", "groq"] = "demo"
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    answer_model: str = "gpt-4o-mini"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    local_model_cache: Path = Path("./data/models")
    openai_timeout: float = Field(default=60.0, gt=0)

    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=4000)
    top_k: int = Field(default=4, ge=1, le=20)
    min_similarity: float = Field(default=0.15, ge=-1.0, le=1.0)
    max_upload_mb: int = Field(default=10, ge=1, le=50)
    data_dir: Path = Path("./data")

    @model_validator(mode="after")
    def validate_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.app_mode == "openai" and not (self.openai_api_key or "").strip():
            raise ValueError("OPENAI_API_KEY is required when APP_MODE=openai.")
        if self.app_mode == "groq" and not (self.groq_api_key or "").strip():
            raise ValueError("GROQ_API_KEY is required when APP_MODE=groq.")
        return self
