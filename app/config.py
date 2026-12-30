from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Dimension imposée par le schéma SQL (chunks.embedding vector(1024)).
# gemini-embedding-001 accepte outputDimensionality entre 128 et 3072.
EMBEDDING_DIM = 1024


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    chat_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    request_timeout_s: float = Field(default=60.0, gt=0)

    database_url: str = "postgresql://rag:rag@db:5432/rag"

    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0)
    top_k: int = Field(default=4, ge=1, le=10)
    max_upload_mb: int = Field(default=10, ge=1, le=100)

    chat_input_price_per_1m: float = Field(default=0.30, ge=0)
    chat_output_price_per_1m: float = Field(default=2.50, ge=0)
    embedding_price_per_1m: float = Field(default=0.15, ge=0)

    @model_validator(mode="after")
    def validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP doit être inférieur à CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
