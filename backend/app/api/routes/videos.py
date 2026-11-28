"""Endpoints for validating a YouTube video and retrieving its transcript."""

from fastapi import APIRouter, HTTPException, status

from app.core.dependencies import (
    get_answer_service,
    get_embedding_provider,
    get_transcript_store,
)
from app.schemas.video import (
    ChatRequest,
    ChatResponse,
    RetrievedChunkResponse,
    TranscriptSearchRequest,
    TranscriptSearchResponse,
    TranscriptResponse,
    TranscriptSegmentResponse,
    VideoIngestRequest,
    VideoIngestResponse,
    VideoMetadataResponse,
)
from app.services.answer_service import GeminiConfigurationError, GeminiGenerationError
from app.services.indexing_service import index_transcript, search_transcript
from app.services.metadata_service import get_video_metadata
from app.services.transcript_service import (
    TranscriptNotAvailableError,
    TranscriptProviderError,
    VideoNotAvailableError,
    fetch_transcript,
)
from app.services.youtube_url import InvalidYouTubeUrlError, parse_youtube_url
from app.services.vector_store import VideoNotIndexedError


router = APIRouter(prefix="/api/videos", tags=["videos"])


@router.post("/ingest", response_model=VideoIngestResponse)
def ingest_video(request: VideoIngestRequest) -> VideoIngestResponse:
    """Validate a video URL, retrieve captions, and index its transcript."""
    try:
        video = parse_youtube_url(request.url)
    except InvalidYouTubeUrlError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_youtube_url", "message": str(error)},
        ) from error

    metadata = get_video_metadata(video)
    try:
        transcript = fetch_transcript(video.video_id)
    except TranscriptNotAvailableError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "transcript_unavailable", "message": str(error)},
        ) from error
    except VideoNotAvailableError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "video_unavailable", "message": str(error)},
        ) from error
    except TranscriptProviderError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "transcript_provider_error", "message": str(error)},
        ) from error

    try:
        chunks = index_transcript(
            video.video_id,
            transcript.segments,
            get_embedding_provider(),
            get_transcript_store(),
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "indexing_error", "message": f"Could not index the transcript: {error}"},
        ) from error

    return VideoIngestResponse(
        processing_status="indexed",
        video=VideoMetadataResponse(**metadata.__dict__),
        transcript=TranscriptResponse(
            language=transcript.language,
            language_code=transcript.language_code,
            is_generated=transcript.is_generated,
            segment_count=len(transcript.segments),
            segments=[TranscriptSegmentResponse(**segment.__dict__) for segment in transcript.segments],
        ),
        indexed_chunk_count=len(chunks),
    )


@router.post("/search", response_model=TranscriptSearchResponse)
def search_video_transcript(request: TranscriptSearchRequest) -> TranscriptSearchResponse:
    """Retrieve relevant transcript chunks without generating an answer."""
    try:
        matches = search_transcript(
            request.video_id,
            request.question,
            request.top_k,
            get_embedding_provider(),
            get_transcript_store(),
        )
    except VideoNotIndexedError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "video_not_indexed", "message": str(error)},
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_search", "message": str(error)},
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "search_error", "message": f"Could not search the transcript: {error}"},
        ) from error

    return TranscriptSearchResponse(
        video_id=request.video_id,
        matches=[RetrievedChunkResponse(**match.__dict__) for match in matches],
    )


@router.post("/chat", response_model=ChatResponse)
def chat_with_video(request: ChatRequest) -> ChatResponse:
    """Retrieve transcript evidence and generate a Gemini-grounded answer."""
    try:
        matches = search_transcript(
            request.video_id,
            request.question,
            request.top_k,
            get_embedding_provider(),
            get_transcript_store(),
        )
    except VideoNotIndexedError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "video_not_indexed", "message": str(error)},
        ) from error
    except (RuntimeError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "retrieval_error", "message": "Could not retrieve transcript context."},
        ) from error

    try:
        generated_answer = get_answer_service().answer(request.question, matches)
    except GeminiConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "gemini_not_configured", "message": str(error)},
        ) from error
    except GeminiGenerationError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"code": "gemini_generation_error", "message": str(error)},
        ) from error

    return ChatResponse(
        video_id=request.video_id,
        answer=generated_answer.answer,
        sources=[RetrievedChunkResponse(**source.__dict__) for source in generated_answer.sources],
    )
