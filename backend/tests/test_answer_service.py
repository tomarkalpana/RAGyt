import pytest

from app.services.answer_service import (
    GeminiAnswerService,
    GeminiConfigurationError,
    GeminiGenerationError,
    _build_transcript_fallback,
)
from app.services.vector_store import RetrievedChunk


class FakeResponse:
    text = "The transcript says the presenter introduces Python lists."


class FakeModels:
    def __init__(self) -> None:
        self.request: dict | None = None

    def generate_content(self, **kwargs):
        self.request = kwargs
        return FakeResponse()


class FakeGeminiClient:
    def __init__(self) -> None:
        self.models = FakeModels()


class FailingModels:
    def __init__(self, status_code: int | None) -> None:
        self.status_code = status_code

    def generate_content(self, **_kwargs):
        error = RuntimeError("Gemini request failed")
        error.status_code = self.status_code
        raise error


class FailingGeminiClient:
    def __init__(self, status_code: int | None) -> None:
        self.models = FailingModels(status_code)


def _source() -> RetrievedChunk:
    return RetrievedChunk(
        text="The presenter introduces Python lists at the start of the lesson.",
        start_seconds=12.0,
        end_seconds=20.0,
        chunk_index=0,
        distance=0.1,
    )


def test_answer_service_sends_a_grounded_prompt_and_returns_sources() -> None:
    client = FakeGeminiClient()
    service = GeminiAnswerService("test-key", "gemini-test", client=client)

    result = service.answer("What is introduced?", [_source()])

    assert result.answer == "The transcript says the presenter introduces Python lists."
    assert result.sources == [_source()]
    assert "Use only the supplied transcript excerpts as evidence." in client.models.request["contents"]
    assert "provide the supported part rather than refusing" in client.models.request["contents"]
    assert "0:12–0:20" in client.models.request["contents"]
    assert client.models.request["config"]["thinking_config"]["thinking_level"] == "low"
    assert client.models.request["config"]["max_output_tokens"] == 1_024


def test_answer_service_requires_an_api_key() -> None:
    with pytest.raises(GeminiConfigurationError):
        GeminiAnswerService(None, "gemini-test")


def test_answer_service_rejects_empty_context() -> None:
    service = GeminiAnswerService("test-key", "gemini-test", client=FakeGeminiClient())

    with pytest.raises(GeminiGenerationError):
        service.answer("What is introduced?", [])


def test_answer_service_explains_a_gemini_rate_limit() -> None:
    service = GeminiAnswerService("test-key", "gemini-test", client=FailingGeminiClient(429))

    with pytest.raises(GeminiGenerationError, match="request limit"):
        service.answer("What is introduced?", [_source()])


def test_answer_service_creates_a_concise_transcript_answer_when_gemini_is_unreachable() -> None:
    service = GeminiAnswerService("test-key", "gemini-test", client=FailingGeminiClient(None))

    result = service.answer("What is introduced?", [_source()])

    assert result.answer.startswith("Based on the video transcript:")
    assert "(0:12)" in result.answer
    assert "Python lists" in result.answer
    assert result.sources == [_source()]


def test_transcript_fallback_extracts_requested_numbered_items() -> None:
    chunks = [
        RetrievedChunk("Starting off strong with number one and that is regular blowouts.", 50, 60, 1, 0),
        RetrievedChunk("For number two, that is laser hair removal sessions and waxing.", 190, 200, 2, 0),
        RetrievedChunk("For number three, those are disposable eye masks.", 330, 340, 3, 0),
    ]

    answer = _build_transcript_fallback("What are the first 3 things?", chunks)

    assert answer == (
        "The first 3 are:\n"
        "1. regular blowouts (0:50)\n"
        "2. laser hair removal sessions and waxing (3:10)\n"
        "3. disposable eye masks (5:30)"
    )


def test_overview_fallback_discloses_unavailable_model_and_uses_multiple_timestamps() -> None:
    chunks = [
        RetrievedChunk(f"This is a sufficiently descriptive transcript sentence number {index}.", index * 60, index * 60 + 30, index, 0)
        for index in range(8)
    ]

    answer = _build_transcript_fallback("What's the video about?", chunks)

    assert "Gemini is temporarily unavailable" in answer
    assert "representative transcript excerpts" in answer
    assert "0:00" in answer
    assert "5:00" in answer
