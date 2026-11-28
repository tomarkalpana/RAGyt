from pathlib import Path
from uuid import uuid4

from app.services.chunking_service import TranscriptChunk
from app.services.vector_store import ChromaTranscriptStore, VideoNotIndexedError


def _test_database_path() -> Path:
    """Use a workspace-local ignored folder; sandbox temp directories are unavailable."""
    return Path(__file__).resolve().parents[1] / ".test-artifacts" / uuid4().hex


def test_store_persists_and_filters_chunks_by_video() -> None:
    database_path = _test_database_path()
    store = ChromaTranscriptStore(database_path)
    store.replace_video_chunks(
        "video-one01",
        [
            TranscriptChunk(0, "Python lists are mutable.", 0.0, 4.0),
            TranscriptChunk(1, "Python dictionaries use key value pairs.", 4.0, 8.0),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    store.replace_video_chunks(
        "video-two02",
        [TranscriptChunk(0, "Java has classes.", 0.0, 3.0)],
        [[-1.0, 0.0]],
    )

    matches = store.search("video-one01", [1.0, 0.0], top_k=4)

    assert len(matches) == 2
    assert matches[0].text == "Python lists are mutable."
    assert all(match.text != "Java has classes." for match in matches)

    reopened_store = ChromaTranscriptStore(database_path)
    reopened_matches = reopened_store.search("video-one01", [1.0, 0.0], top_k=1)
    assert reopened_matches[0].chunk_index == 0


def test_store_reports_an_unindexed_video() -> None:
    store = ChromaTranscriptStore(_test_database_path())

    try:
        store.search("missingvid01", [1.0, 0.0])
    except VideoNotIndexedError as error:
        assert str(error) == "This video has not been indexed yet."
    else:
        raise AssertionError("Expected an unindexed video to raise VideoNotIndexedError.")


def test_store_returns_opening_chunks_in_transcript_order() -> None:
    database_path = _test_database_path()
    store = ChromaTranscriptStore(database_path)
    store.replace_video_chunks(
        "orderedvideo",
        [
            TranscriptChunk(0, "First item", 0.0, 1.0),
            TranscriptChunk(1, "Second item", 1.0, 2.0),
            TranscriptChunk(2, "Third item", 2.0, 3.0),
        ],
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
    )

    chunks = store.get_chunks_in_order("orderedvideo", limit=2)

    assert [chunk.text for chunk in chunks] == ["First item", "Second item"]
    assert all(chunk.distance == 0.0 for chunk in chunks)


def test_store_selects_chunks_across_the_video_timeline() -> None:
    store = ChromaTranscriptStore(_test_database_path())
    chunks = [TranscriptChunk(index, f"Transcript passage {index}", index * 10.0, (index + 1) * 10.0) for index in range(9)]
    store.replace_video_chunks("spreadvideo", chunks, [[float(index), 1.0] for index in range(9)])

    selected = store.get_chunks_across_video("spreadvideo", limit=5)

    assert [chunk.chunk_index for chunk in selected] == [0, 2, 4, 6, 8]
