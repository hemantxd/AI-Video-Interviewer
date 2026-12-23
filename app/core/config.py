from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "AI Interviewer"
    api_v1_prefix: str = "/api/v1"

    database_url: str = "sqlite+pysqlite:///./ai_interviewer.db"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = 30.0
    groq_max_retries: int = 2

    beyond_presence_api_key: str = ""
    beyond_presence_agent_id: str = ""
    beyond_presence_avatar_id: str = ""
    beyond_presence_api_url: str = "https://api.bey.dev/v1"
    beyond_presence_timeout_seconds: float = 15.0

    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    rag_embedding_dim: int = Field(default=768, ge=128, le=3072)
    rag_timeout_seconds: float = 15.0
    rag_top_k: int = Field(default=3, ge=1, le=8)
    rag_max_context_chars: int = Field(default=1400, ge=300, le=6000)

    upload_dir: str = "./uploads"
    max_upload_size_mb: int = Field(default=5, ge=1, le=50)
    min_resume_text_chars: int = Field(default=80, ge=20)
    max_resume_text_chars: int = Field(default=25000, ge=1000)
    max_answer_chars: int = Field(default=8000, ge=200)
    default_question_count: int = Field(default=8, ge=3, le=15)

    frontend_origin: str = "http://localhost:3000"
    auth_secret_key: str = "change-me-in-production-render-secret"
    auth_token_ttl_hours: int = Field(default=168, ge=1, le=720)
    rate_limit_per_minute: int = Field(default=60, ge=5)
    upload_rate_limit_per_minute: int = Field(default=15, ge=1)
    data_retention_days: int = Field(default=30, ge=1)

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        if isinstance(value, str):
            url = value.strip()
            if url.startswith("postgres://"):
                return "postgresql+psycopg://" + url[len("postgres://") :]
            if url.startswith("postgresql://"):
                return "postgresql+psycopg://" + url[len("postgresql://") :]
            return url
        return value

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir).resolve()

    @property
    def allowed_origins(self) -> list[str]:
        origins = [o.strip() for o in self.frontend_origin.split(",") if o.strip()]
        if self.app_env == "development":
            for local in ("http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5173"):
                if local not in origins:
                    origins.append(local)
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
