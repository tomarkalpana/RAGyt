"""Application paths and constants that do not contain secrets."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHROMA_PERSIST_DIRECTORY = PROJECT_ROOT / "data" / "chroma"
CHROMA_COLLECTION_NAME = "youtube_transcript_chunks"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class Settings(BaseSettings):
    """Settings read only from environment variables and the ignored local .env."""

    gemini_api_key: str | None = None
    # Flash-Lite is free-tier eligible and responded reliably for transcript summaries.
    gemini_model: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / "backend" / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
