import pytest
from fastapi import HTTPException

from app.api.routes.videos import chat_with_video, ingest_video, search_video_transcript
from app.schemas.video import ChatRequest, TranscriptSearchRequest, VideoIngestRequest
from app.services.answer_service import GeneratedAnswer, GeminiConfigurationError
from app.services.metadata_service import VideoMetadata
from app.services.transcript_service import (
    TranscriptData,
    TranscriptNotAvailableError,
    TranscriptProviderError,
    TranscriptSegment,
)
from app.services.vector_store import RetrievedChunk


class FakeEmbeddingProvider:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(index), 1.0] for index, _ in enumerate(texts)]

    def embed_query(self, _text: str) -> list[float]:
        return [0.0, 1.0]


class FakeStore:
    def __init__(self) -> None:
        self.indexed_chunk_count = 0

    def replace_video_chunks(self, _video_id, chunks, embeddings) -> None:
        assert len(chunks) == len(embeddings)
        self.indexed_chunk_count = len(chunks)

    def search(self, _video_id, _embedding, *, top_k: int):
        return [
            RetrievedChunk(
                text="Relevant transcript passage",
                start_seconds=2.0,
                end_seconds=7.0,
                chunk_index=0,
                distance=0.12,
            )
        ][:top_k]


def test_ingest_returns_metadata_and_clean_transcript(monkeypatch) -> None:
    store = FakeStore()
    monkeypatch.setattr("app.api.routes.videos.get_embedding_provider", FakeEmbeddingProvider)
    monkeypatch.setattr("app.api.routes.videos.get_transcript_store", lambda: store)
    monkeypatch.setattr(
        "app.api.routes.videos.get_video_metadata",
        lambda _video: VideoMetadata(
            video_id="dQw4w9WgXcQ",
            canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="Example video",
            author_name="Example channel",
            thumbnail_url="https://example.com/thumbnail.jpg",
            metadata_available=True,
        ),
    )
    monkeypatch.setattr(
        "app.api.routes.videos.fetch_transcript",
        lambda _video_id: TranscriptData(
            language="English",
            language_code="en",
            is_generated=False,
            segments=[TranscriptSegment("Hello world", 0.0, 1.5)],
        ),
    )

    response = ingest_video(VideoIngestRequest(url="https://youtu.be/dQw4w9WgXcQ"))

    assert response.processing_status == "indexed"
    assert response.indexed_chunk_count == 1
    assert response.video.title == "Example video"
    assert response.transcript.segments[0].model_dump() == {
        "text": "Hello world",
        "start_seconds": 0.0,
        "duration_seconds": 1.5,
    }


def test_ingest_reports_invalid_url() -> None:
    with pytest.raises(HTTPException) as raised:
        ingest_video(VideoIngestRequest(url="https://example.com/video"))

    assert raised.value.status_code == 400
    assert raised.value.detail["code"] == "invalid_youtube_url"


def test_ingest_reports_missing_transcript(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.api.routes.videos.get_video_metadata",
        lambda _video: VideoMetadata(
            video_id="dQw4w9WgXcQ",
            canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title=None,
            author_name=None,
            thumbnail_url=None,
            metadata_available=False,
        ),
    )
    monkeypatch.setattr(
        "app.api.routes.videos.fetch_transcript",
        lambda _video_id: (_ for _ in ()).throw(
            TranscriptNotAvailableError("Captions are disabled for this video.")
        ),
    )

    with pytest.raises(HTTPException) as raised:
        ingest_video(
            VideoIngestRequest(url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        )

    assert raised.value.status_code == 422
    assert raised.value.detail == {
        "code": "transcript_unavailable",
        "message": "Captions are disabled for this video.",
    }


def test_ingest_reports_transcript_provider_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.api.routes.videos.get_video_metadata",
        lambda _video: VideoMetadata(
            video_id="dQw4w9WgXcQ",
            canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title=None,
            author_name=None,
            thumbnail_url=None,
            metadata_available=False,
        ),
    )
    monkeypatch.setattr(
        "app.api.routes.videos.fetch_transcript",
        lambda _video_id: (_ for _ in ()).throw(
            TranscriptProviderError("Could not reach YouTube to retrieve the transcript.")
        ),
    )

    with pytest.raises(HTTPException) as raised:
        ingest_video(
            VideoIngestRequest(url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        )

    assert raised.value.status_code == 503
    assert raised.value.detail["code"] == "transcript_provider_error"


def test_search_returns_matches_from_the_requested_video(monkeypatch) -> None:
    monkeypatch.setattr("app.api.routes.videos.get_embedding_provider", FakeEmbeddingProvider)
    monkeypatch.setattr("app.api.routes.videos.get_transcript_store", FakeStore)

    response = search_video_transcript(
        TranscriptSearchRequest(
            video_id="dQw4w9WgXcQ", question="What is discussed?", top_k=1
        )
    )

    assert response.video_id == "dQw4w9WgXcQ"
    assert response.matches[0].text == "Relevant transcript passage"


def test_chat_returns_answer_and_retrieval_sources(monkeypatch) -> None:
    class FakeAnswerService:
        def answer(self, _question: str, matches: list[RetrievedChunk]) -> GeneratedAnswer:
            return GeneratedAnswer(answer="The transcript discusses the topic.", sources=matches)

    monkeypatch.setattr("app.api.routes.videos.get_embedding_provider", FakeEmbeddingProvider)
    monkeypatch.setattr("app.api.routes.videos.get_transcript_store", FakeStore)
    monkeypatch.setattr("app.api.routes.videos.get_answer_service", FakeAnswerService)

    response = chat_with_video(
        ChatRequest(video_id="dQw4w9WgXcQ", question="What is discussed?", top_k=1)
    )

    assert response.answer == "The transcript discusses the topic."
    assert response.sources[0].start_seconds == 2.0


def test_chat_reports_missing_gemini_configuration(monkeypatch) -> None:
    monkeypatch.setattr("app.api.routes.videos.get_embedding_provider", FakeEmbeddingProvider)
    monkeypatch.setattr("app.api.routes.videos.get_transcript_store", FakeStore)
    monkeypatch.setattr(
        "app.api.routes.videos.get_answer_service",
        lambda: (_ for _ in ()).throw(GeminiConfigurationError("Add GEMINI_API_KEY.")),
    )

    with pytest.raises(HTTPException) as raised:
        chat_with_video(ChatRequest(video_id="dQw4w9WgXcQ", question="What is discussed?"))

    assert raised.value.status_code == 503
    assert raised.value.detail["code"] == "gemini_not_configured"
