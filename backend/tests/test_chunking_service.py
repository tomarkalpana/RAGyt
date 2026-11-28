from app.services.chunking_service import chunk_transcript
from app.services.transcript_service import TranscriptSegment


def test_chunking_preserves_time_ranges_and_overlap() -> None:
    segments = [
        TranscriptSegment("Alpha", 0.0, 1.0),
        TranscriptSegment("Bravo", 1.0, 1.0),
        TranscriptSegment("Charlie", 2.0, 1.0),
    ]

    chunks = chunk_transcript(segments, max_characters=12, overlap_segments=1)

    assert [chunk.text for chunk in chunks] == ["Alpha Bravo", "Bravo Charlie"]
    assert chunks[0].start_seconds == 0.0
    assert chunks[1].start_seconds == 1.0
    assert chunks[1].end_seconds == 3.0
