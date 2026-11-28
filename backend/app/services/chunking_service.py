"""Turn timestamped caption segments into retrieval-friendly text chunks."""

from dataclasses import dataclass
from typing import Sequence

from app.services.transcript_service import TranscriptSegment


@dataclass(frozen=True)
class TranscriptChunk:
    """A contiguous transcript passage with a time range in the source video."""

    index: int
    text: str
    start_seconds: float
    end_seconds: float


def chunk_transcript(
    segments: Sequence[TranscriptSegment],
    *,
    max_characters: int = 1_000,
    overlap_segments: int = 2,
) -> list[TranscriptChunk]:
    """Group caption segments into overlapping chunks without losing timestamps.

    Character length keeps the algorithm easy to understand and avoids adding a
    tokenizer dependency. Later retrieval receives chunks rather than isolated
    captions, while the small overlap preserves context at chunk boundaries.
    """
    if max_characters <= 0:
        raise ValueError("max_characters must be greater than zero.")
    if overlap_segments < 0:
        raise ValueError("overlap_segments cannot be negative.")

    non_empty_segments = [segment for segment in segments if segment.text.strip()]
    if not non_empty_segments:
        return []

    chunks: list[TranscriptChunk] = []
    current: list[TranscriptSegment] = []

    for segment in non_empty_segments:
        candidate = _join_text([*current, segment])
        if current and len(candidate) > max_characters:
            chunks.append(_make_chunk(len(chunks), current))
            overlap = current[-overlap_segments:] if overlap_segments else []
            current = [*overlap, segment]
        else:
            current.append(segment)

    if current:
        chunks.append(_make_chunk(len(chunks), current))

    return chunks


def _make_chunk(index: int, segments: Sequence[TranscriptSegment]) -> TranscriptChunk:
    first_segment = segments[0]
    last_segment = segments[-1]
    return TranscriptChunk(
        index=index,
        text=_join_text(segments),
        start_seconds=first_segment.start_seconds,
        end_seconds=last_segment.start_seconds + last_segment.duration_seconds,
    )


def _join_text(segments: Sequence[TranscriptSegment]) -> str:
    return " ".join(segment.text.strip() for segment in segments if segment.text.strip())
