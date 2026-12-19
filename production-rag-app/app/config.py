"""Configuration lives outside source code. Never commit an API key."""
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    provider: Literal["openai", "ollama"] = "openai"
    openai_api_key: SecretStr | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3.2:3b"
    ollama_embedding_model: str = "nomic-embed-text"

    # URL mode is suitable for a separate Qdrant service.
    # An empty URL uses embedded Qdrant on disk (single process only).
    qdrant_url: str = "http://localhost:6333"
    qdrant_path: str = "./qdrant_data"
    qdrant_api_key: SecretStr | None = None
    collection_prefix: str = Field(default="doctrace", pattern=r"^[a-zA-Z0-9_-]{1,40}$")

    chunk_size: int = Field(default=850, ge=200, le=2000)
    chunk_overlap: int = Field(default=120, ge=0, le=400)
    min_score: float = Field(default=0.30, ge=0.0, le=1.0)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=25 * 1024 * 1024)
    max_pages: int = Field(default=80, ge=1, le=200)
    max_chars: int = Field(default=300_000, ge=1000, le=500_000)
    max_chunks: int = Field(default=400, ge=1, le=600)
    top_k: int = Field(default=4, ge=1, le=10)

    # In development this can be blank. Set a strong key for shared deployments.
    api_key: SecretStr | None = None
    environment: Literal["development", "production"] = "development"

    @model_validator(mode="after")
    def validate_settings(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.environment == "production":
            if not self.api_key or len(self.api_key.get_secret_value()) < 32:
                raise ValueError("production requires an API_KEY of at least 32 characters")
            if not self.qdrant_url:
                raise ValueError("production requires a separate Qdrant service")
        return self

    @property
    def embedding_model(self):
        return self.openai_embedding_model if self.provider == "openai" else self.ollama_embedding_model
