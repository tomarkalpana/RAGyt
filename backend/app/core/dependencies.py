"""Cached heavyweight services shared by API requests."""

from functools import lru_cache

from app.core.settings import Settings
from app.services.answer_service import GeminiAnswerService
from app.services.embedding_service import SentenceTransformerEmbeddingService
from app.services.vector_store import ChromaTranscriptStore


@lru_cache
def get_embedding_provider() -> SentenceTransformerEmbeddingService:
    """Load the local embedding model once per backend process."""
    return SentenceTransformerEmbeddingService()


@lru_cache
def get_transcript_store() -> ChromaTranscriptStore:
    """Open the persistent vector store once per backend process."""
    return ChromaTranscriptStore()


def get_settings() -> Settings:
    """Read local configuration when it is needed.

    This lets a developer save backend/.env while the reload server is running
    and retry a request without retaining an earlier missing-key result.
    """
    return Settings()


def get_answer_service() -> GeminiAnswerService:
    """Create an answer service using a backend-only Gemini API key."""
    settings = get_settings()
    return GeminiAnswerService(settings.gemini_api_key, settings.gemini_model)
