"""Persistent ChromaDB storage for a video's embedded transcript chunks."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.core.settings import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIRECTORY
from app.services.chunking_service import TranscriptChunk


class VideoNotIndexedError(LookupError):
    """Raised when a similarity search targets a video with no stored chunks."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A matching transcript chunk returned by vector similarity search."""

    text: str
    start_seconds: float
    end_seconds: float
    chunk_index: int
    distance: float


class ChromaTranscriptStore:
    """Store precomputed embeddings in a persistent local Chroma collection."""

    def __init__(
        self,
        persist_directory: Path = CHROMA_PERSIST_DIRECTORY,
        collection_name: str = CHROMA_COLLECTION_NAME,
    ) -> None:
        import chromadb

        self.collection_name = collection_name
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Embedded transcript chunks grouped by YouTube video ID."},
            embedding_function=None,
        )

    def replace_video_chunks(
        self,
        video_id: str,
        chunks: Sequence[TranscriptChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Replace prior chunks for one video, making re-ingestion idempotent."""
        if len(chunks) != len(embeddings):
            raise ValueError("Every transcript chunk must have exactly one embedding.")
        if not chunks:
            raise ValueError("At least one transcript chunk is required for indexing.")

        existing = self._collection.get(where={"video_id": video_id}, include=[])
        existing_ids = existing.get("ids", [])
        if existing_ids:
            self._collection.delete(ids=existing_ids)

        self._collection.upsert(
            ids=[f"{video_id}:{chunk.index}" for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=[list(embedding) for embedding in embeddings],
            metadatas=[
                {
                    "video_id": video_id,
                    "chunk_index": chunk.index,
                    "start_seconds": chunk.start_seconds,
                    "end_seconds": chunk.end_seconds,
                }
                for chunk in chunks
            ],
        )

    def search(
        self,
        video_id: str,
        query_embedding: Sequence[float],
        *,
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Find the nearest chunks belonging only to the requested video."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        stored_chunks = self._collection.get(where={"video_id": video_id}, include=[])
        stored_count = len(stored_chunks.get("ids", []))
        if not stored_count:
            raise VideoNotIndexedError("This video has not been indexed yet.")

        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=min(top_k, stored_count),
            where={"video_id": video_id},
            include=["documents", "metadatas", "distances"],
        )
        documents = result.get("documents", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        distances = result.get("distances", [[]])[0] or []
        if not documents:
            raise VideoNotIndexedError("This video has not been indexed yet.")

        return [
            RetrievedChunk(
                text=document,
                start_seconds=float(metadata["start_seconds"]),
                end_seconds=float(metadata["end_seconds"]),
                chunk_index=int(metadata["chunk_index"]),
                distance=float(distance),
            )
            for document, metadata, distance in zip(documents, metadatas, distances, strict=True)
        ]

    def get_chunks_in_order(self, video_id: str, *, limit: int) -> list[RetrievedChunk]:
        """Return the opening chunks in video order for ordinal/list questions.

        Similarity search is useful for concepts, but a question such as
        "what are the first three items?" needs the beginning of a numbered
        transcript in its original order.
        """
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        result = self._collection.get(
            where={"video_id": video_id}, include=["documents", "metadatas"]
        )
        documents = result.get("documents", []) or []
        metadatas = result.get("metadatas", []) or []
        if not documents:
            raise VideoNotIndexedError("This video has not been indexed yet.")

        ordered_chunks = sorted(
            zip(documents, metadatas, strict=True),
            key=lambda item: int(item[1]["chunk_index"]),
        )[:limit]
        return [
            RetrievedChunk(
                text=document,
                start_seconds=float(metadata["start_seconds"]),
                end_seconds=float(metadata["end_seconds"]),
                chunk_index=int(metadata["chunk_index"]),
                distance=0.0,
            )
            for document, metadata in ordered_chunks
        ]

    def get_chunks_across_video(self, video_id: str, *, limit: int) -> list[RetrievedChunk]:
        """Select transcript chunks spread across the full video timeline."""
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        result = self._collection.get(
            where={"video_id": video_id}, include=["documents", "metadatas"]
        )
        documents = result.get("documents", []) or []
        metadatas = result.get("metadatas", []) or []
        if not documents:
            raise VideoNotIndexedError("This video has not been indexed yet.")

        ordered_chunks = sorted(
            zip(documents, metadatas, strict=True),
            key=lambda item: int(item[1]["chunk_index"]),
        )
        if len(ordered_chunks) > limit:
            if limit == 1:
                indices = [len(ordered_chunks) // 2]
            else:
                indices = [
                    round(position * (len(ordered_chunks) - 1) / (limit - 1))
                    for position in range(limit)
                ]
            ordered_chunks = [ordered_chunks[index] for index in indices]

        return [
            RetrievedChunk(
                text=document,
                start_seconds=float(metadata["start_seconds"]),
                end_seconds=float(metadata["end_seconds"]),
                chunk_index=int(metadata["chunk_index"]),
                distance=0.0,
            )
            for document, metadata in ordered_chunks
        ]
