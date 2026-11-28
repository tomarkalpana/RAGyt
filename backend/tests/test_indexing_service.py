from app.services.indexing_service import search_transcript
from app.services.vector_store import RetrievedChunk


class _EmbeddingProvider:
    def embed_query(self, _question: str) -> list[float]:
        raise AssertionError("Ordinal questions should not use semantic embeddings.")


class _OrderedStore:
    def get_chunks_in_order(self, video_id: str, *, limit: int) -> list[RetrievedChunk]:
        assert video_id == "orderedvideo"
        assert limit == 10
        return [RetrievedChunk("First item", 0.0, 1.0, 0, 0.0)]


class _OverviewStore:
    def get_chunks_across_video(self, video_id: str, *, limit: int) -> list[RetrievedChunk]:
        assert video_id == "overviewvid"
        assert limit == 16
        return [RetrievedChunk("Middle of video", 300.0, 310.0, 10, 0.0)]


def test_first_items_question_uses_chronological_retrieval() -> None:
    result = search_transcript(
        "orderedvideo",
        "What are the first three things?",
        10,
        _EmbeddingProvider(),
        _OrderedStore(),
    )

    assert result[0].text == "First item"


def test_video_overview_uses_representative_chunks_without_query_embedding() -> None:
    result = search_transcript(
        "overviewvid",
        "What's the video about?",
        12,
        _EmbeddingProvider(),
        _OverviewStore(),
    )

    assert result[0].text == "Middle of video"


def test_all_items_question_uses_a_wider_chronological_window() -> None:
    class FullListStore:
        def get_chunks_in_order(self, video_id: str, *, limit: int) -> list[RetrievedChunk]:
            assert video_id == "orderedvideo"
            assert limit == 40
            return [RetrievedChunk("First item", 0.0, 1.0, 0, 0.0)]

    result = search_transcript(
        "orderedvideo",
        "List all 10 things she does not buy.",
        10,
        _EmbeddingProvider(),
        FullListStore(),
    )

    assert result[0].text == "First item"
