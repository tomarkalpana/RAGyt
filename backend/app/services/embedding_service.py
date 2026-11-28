"""Sentence Transformer embeddings behind a small, replaceable interface."""

from collections.abc import Sequence
from typing import Protocol

from app.core.settings import EMBEDDING_MODEL_NAME


class EmbeddingProvider(Protocol):
    """The vector-store-facing behavior needed from an embedding model."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbeddingService:
    """Create normalized local embeddings using a small Sentence Transformer model."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        # Importing here prevents unit tests with fake embeddings from loading
        # PyTorch and downloading a model.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("A search question cannot be empty.")
        return self.embed_documents([text])[0]
