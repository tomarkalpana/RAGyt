"""Transcript retrieval and normalization, isolated from HTTP routes."""

from dataclasses import dataclass
from html import unescape
import re
from typing import Iterable

from requests import RequestException
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    CouldNotRetrieveTranscript,
    IpBlocked,
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
)


class TranscriptError(Exception):
    """Base class for errors that can be safely shown to API clients."""


class TranscriptNotAvailableError(TranscriptError):
    """The video is accessible but has no usable transcript."""


class VideoNotAvailableError(TranscriptError):
    """The video itself cannot be accessed."""


class TranscriptProviderError(TranscriptError):
    """YouTube or the transcript provider could not complete the request."""


@dataclass(frozen=True)
class TranscriptSegment:
    text: str
    start_seconds: float
    duration_seconds: float


@dataclass(frozen=True)
class TranscriptData:
    language: str
    language_code: str
    is_generated: bool
    segments: list[TranscriptSegment]


def fetch_transcript(video_id: str, languages: Iterable[str] = ("en",)) -> TranscriptData:
    """Fetch and clean a transcript, preferring captions in the requested languages."""
    try:
        fetched_transcript = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
    except TranscriptsDisabled as error:
        raise TranscriptNotAvailableError("Captions are disabled for this video.") from error
    except NoTranscriptFound as error:
        raise TranscriptNotAvailableError(
            "No transcript was found in one of the requested languages."
        ) from error
    except VideoUnavailable as error:
        raise VideoNotAvailableError("This YouTube video is unavailable.") from error
    except (IpBlocked, RequestBlocked, PoTokenRequired) as error:
        raise TranscriptProviderError(
            "YouTube temporarily blocked transcript retrieval. Please try another video later."
        ) from error
    except CouldNotRetrieveTranscript as error:
        raise TranscriptProviderError(
            "The transcript could not be retrieved from YouTube. Please try again later."
        ) from error
    except RequestException as error:
        raise TranscriptProviderError(
            "Could not reach YouTube to retrieve the transcript. Please try again later."
        ) from error

    segments = [
        TranscriptSegment(
            text=_clean_caption(snippet.text),
            start_seconds=float(snippet.start),
            duration_seconds=float(snippet.duration),
        )
        for snippet in fetched_transcript
        if _clean_caption(snippet.text)
    ]

    if not segments:
        raise TranscriptNotAvailableError("The available transcript does not contain any text.")

    return TranscriptData(
        language=fetched_transcript.language,
        language_code=fetched_transcript.language_code,
        is_generated=fetched_transcript.is_generated,
        segments=segments,
    )


def _clean_caption(text: str) -> str:
    """Remove markup artifacts and normalize whitespace without changing meaning."""
    return re.sub(r"\s+", " ", unescape(text)).strip()
