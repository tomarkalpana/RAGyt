"""Data exchanged by the video transcript API."""

from typing import Literal

from pydantic import BaseModel, Field


class VideoIngestRequest(BaseModel):
    """A request to retrieve a video's transcript for later indexing."""

    url: str = Field(min_length=1, description="A supported YouTube video URL.")


class VideoMetadataResponse(BaseModel):
    """Public video details obtained without an API key when available."""

    video_id: str
    canonical_url: str
    title: str | None = None
    author_name: str | None = None
    thumbnail_url: str | None = None
    metadata_available: bool


class TranscriptSegmentResponse(BaseModel):
    """One caption segment with its position in the video."""

    text: str
    start_seconds: float
    duration_seconds: float


class TranscriptResponse(BaseModel):
    """Caption data returned by YouTube."""

    language: str
    language_code: str
    is_generated: bool
    segment_count: int
    segments: list[TranscriptSegmentResponse]


class VideoIngestResponse(BaseModel):
    """A successfully retrieved and indexed video transcript."""

    processing_status: Literal["indexed"]
    video: VideoMetadataResponse
    transcript: TranscriptResponse
    indexed_chunk_count: int


class TranscriptSearchRequest(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    question: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=6, ge=1, le=20)


class RetrievedChunkResponse(BaseModel):
    text: str
    start_seconds: float
    end_seconds: float
    chunk_index: int
    distance: float


class TranscriptSearchResponse(BaseModel):
    video_id: str
    matches: list[RetrievedChunkResponse]


class ChatRequest(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    question: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=6, ge=1, le=20)


class ChatResponse(BaseModel):
    video_id: str
    answer: str
    sources: list[RetrievedChunkResponse]
