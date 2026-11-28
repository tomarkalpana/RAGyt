"""Gemini answer generation constrained to retrieved transcript evidence."""

from dataclasses import dataclass
import logging
import os
import re
from typing import Protocol, Sequence

from app.services.question_intent import is_overview_question
from app.services.vector_store import RetrievedChunk


logger = logging.getLogger(__name__)


class GeminiConfigurationError(RuntimeError):
    """Gemini cannot be used because required local configuration is missing."""


class GeminiGenerationError(RuntimeError):
    """Gemini could not return a usable grounded answer."""


class GeminiClientProtocol(Protocol):
    """Small SDK boundary that allows offline unit tests with a fake client."""

    @property
    def models(self): ...


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    sources: list[RetrievedChunk]


class GeminiAnswerService:
    """Generate concise transcript-grounded answers using Gemini."""

    def __init__(
        self,
        api_key: str | None,
        model_name: str,
        client: GeminiClientProtocol | None = None,
    ) -> None:
        if not api_key:
            raise GeminiConfigurationError(
                "Gemini is not configured. Add GEMINI_API_KEY to backend/.env."
            )

        self.model_name = model_name
        self._client = client or self._create_client(api_key)

    @staticmethod
    def _create_client(api_key: str) -> GeminiClientProtocol:
        try:
            # The installed google-genai 3.x SDK defaults to httpx2. The
            # standard httpx transport is already installed and verified to
            # reach Google's API reliably on this machine.
            os.environ.setdefault("GOOGLE_GENAI_HTTP_CLIENT", "httpx")
            from google import genai
            from google.genai import types

            # Bound provider waits so a connectivity problem does not leave the
            # chat waiting through several long attempts before using the local fallback.
            return genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    # The Gemini API rejects requests with deadlines below 10s.
                    timeout=15_000,
                    retry_options=types.HttpRetryOptions(
                        attempts=1,
                        initial_delay=0.25,
                        max_delay=0.75,
                        exp_base=2,
                        jitter=0.25,
                        http_status_codes=[408, 429, 500, 502, 503, 504],
                    ),
                ),
            )
        except Exception as error:  # SDK initialization errors must not expose secrets.
            raise GeminiConfigurationError("Could not initialize the Gemini client.") from error

    def answer(
        self, question: str, retrieved_chunks: Sequence[RetrievedChunk]
    ) -> GeneratedAnswer:
        if not retrieved_chunks:
            raise GeminiGenerationError("No transcript context was retrieved for this question.")

        prompt = _build_grounded_prompt(question, retrieved_chunks)
        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={
                    "max_output_tokens": 1_024,
                    "thinking_config": {"thinking_level": "low"},
                },
            )
            answer_text = (getattr(response, "text", None) or "").strip()
        except Exception as error:  # The endpoint returns a safe, meaningful API error.
            if _is_temporary_connectivity_failure(error):
                logger.warning(
                    "Gemini generation failed with status %s; returning transcript-only answer.",
                    _error_status(error),
                )
                return GeneratedAnswer(
                    answer=_build_transcript_fallback(question, retrieved_chunks),
                    sources=list(retrieved_chunks),
                )
            logger.exception("Gemini generation failed with status %s", _error_status(error))
            raise GeminiGenerationError(_safe_error_message(error)) from error

        if not answer_text:
            raise GeminiGenerationError(
                "Gemini returned no answer for this transcript context. Please try again."
            )

        return GeneratedAnswer(answer=answer_text, sources=list(retrieved_chunks))


def _build_grounded_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    evidence = "\n\n".join(
        (
            f"[Source {index + 1} | chunk {chunk.chunk_index} | "
            f"{_format_timestamp(chunk.start_seconds)}–{_format_timestamp(chunk.end_seconds)}]\n"
            f"{chunk.text}"
        )
        for index, chunk in enumerate(chunks)
    )
    overview_instruction = (
        "- Treat this as a whole-video overview: explain the central subject, the main "
        "ideas developed across the beginning, middle, and end, and the overall takeaway. "
        "Write a clear, cohesive summary rather than a list of isolated transcript snippets.\n"
        if is_overview_question(question)
        else ""
    )
    return f"""You are an expert assistant answering questions about a YouTube video.

INSTRUCTIONS:
- Base your answer ONLY on the transcript excerpts provided below.
- Use only the supplied transcript excerpts as evidence.
- Give a direct, well-structured, and comprehensive answer in your own words. Do NOT copy-paste raw transcript lines.
- Use clear formatting: use bullet points, numbered lists, bold for key terms, and paragraph breaks to make the answer easy to read.
- If the question asks for a list (e.g. "10 things", "all tips"), carefully extract and present ALL items as a clean numbered list with brief explanations for each.
- If the question asks for a summary, provide a thorough overview covering all main topics discussed.
- Synthesize and connect ideas from across the excerpts into a coherent, insightful response.
- Reference specific timestamps (e.g. "at 3:45") when pointing to key moments, turning points, or specific examples.
- If the excerpts only partially answer the question, clearly state what is covered and what is not, then provide what the transcript supports.
- For partially supported questions, provide the supported part rather than refusing.
- Only say "I can't find that in the provided transcript." when absolutely nothing relevant exists.
- Do NOT invent or assume any details not explicitly stated in the excerpts.
- Keep your tone helpful, clear, and conversational.
{overview_instruction}

Question: {question}

Transcript excerpts:
{evidence}

Your answer:"""


def _format_timestamp(seconds: float) -> str:
    total_seconds = max(0, round(seconds))
    minutes, remaining_seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{remaining_seconds:02d}"
    return f"{minutes}:{remaining_seconds:02d}"


def _build_transcript_fallback(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Build a brief extractive answer when the external model is unavailable.

    It selects a few complete, non-repeated transcript sentences rather than
    exposing whole retrieval chunks. The result remains fully grounded in the
    video and is useful for a local/offline demonstration.
    """
    requested_items = _requested_list_size(question)
    if requested_items:
        list_answer = _extract_numbered_items(chunks, requested_items)
        if list_answer:
            return list_answer

    if is_overview_question(question):
        return _build_overview_fallback(chunks)

    selected: list[tuple[str, RetrievedChunk]] = []
    seen: set[str] = set()
    for chunk in chunks:
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text.strip())
        for sentence in sentences:
            normalized = " ".join(sentence.split())
            key = normalized.casefold()
            if len(normalized) < 30 or key in seen:
                continue
            selected.append((normalized, chunk))
            seen.add(key)
            if len(selected) == 3:
                break
        if len(selected) == 3:
            break

    if not selected:
        selected = [(chunks[0].text.strip(), chunks[0])]

    points = "\n".join(
        f"• {sentence} ({_format_timestamp(chunk.start_seconds)})"
        for sentence, chunk in selected
    )
    return f"Based on the video transcript:\n{points}"


def _build_overview_fallback(chunks: Sequence[RetrievedChunk]) -> str:
    """Show timeline-wide evidence honestly when Gemini cannot synthesize it."""
    excerpts: list[tuple[str, RetrievedChunk]] = []
    seen: set[str] = set()
    for chunk in chunks:
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text.strip())
        sentence = next(
            (" ".join(item.split()) for item in sentences if len(item.strip()) >= 35),
            " ".join(chunk.text.split()),
        )
        normalized = sentence.casefold()
        if sentence and normalized not in seen:
            excerpts.append((sentence, chunk))
            seen.add(normalized)
        if len(excerpts) == 6:
            break

    if not excerpts:
        return "Gemini is temporarily unavailable, and no transcript excerpts were available to summarize."

    points = "\n".join(
        f"- At {_format_timestamp(chunk.start_seconds)}: {sentence}"
        for sentence, chunk in excerpts
    )
    return (
        "Gemini is temporarily unavailable, so I can’t generate a full summary right now. "
        "These representative transcript excerpts are sampled across the video:\n\n"
        f"{points}"
    )


def _requested_list_size(question: str) -> int | None:
    """Return a requested list size for questions such as 'first 3 things'."""
    match = re.search(
        r"\bfirst\s+(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
        r"(?:things|items|tips|suggestions|points)\b",
        question.casefold(),
    )
    if not match:
        return None
    words_to_numbers = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    value = match.group(1)
    return words_to_numbers.get(value, int(value) if value.isdigit() else 0) or None


def _extract_numbered_items(chunks: Sequence[RetrievedChunk], count: int) -> str | None:
    """Extract the actual numbered headings from ordered transcript chunks."""
    items: list[tuple[str, RetrievedChunk]] = []
    pattern = re.compile(
        r"\bnumber\s+(one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
        r"[\s\S]{0,220}?(?:that is|those are)\s+([^.!?]+)",
        re.IGNORECASE,
    )
    for chunk in chunks:
        for match in pattern.finditer(chunk.text):
            item = " ".join(match.group(2).split()).rstrip(",;:")
            if item and all(item.casefold() != known.casefold() for known, _ in items):
                items.append((item, chunk))
            if len(items) == count:
                break
        if len(items) == count:
            break

    if len(items) != count:
        return None

    points = "\n".join(
        f"{index}. {item} ({_format_timestamp(chunk.start_seconds)})"
        for index, (item, chunk) in enumerate(items, start=1)
    )
    return f"The first {count} are:\n{points}"


# Mapping of gRPC/REST string status codes to HTTP equivalents
_GRPC_STATUS_TO_HTTP: dict[str, int] = {
    "UNAUTHENTICATED": 401,
    "PERMISSION_DENIED": 403,
    "NOT_FOUND": 404,
    "RESOURCE_EXHAUSTED": 429,
    "UNAVAILABLE": 503,
    "INTERNAL": 500,
    "INVALID_ARGUMENT": 400,
    "DEADLINE_EXCEEDED": 504,
}


def _error_status(error: Exception) -> int | None:
    """Read an SDK error status without including request data or API keys.

    Handles both integer HTTP status codes and string gRPC status codes
    used by the google-genai SDK v1+.
    """
    # Try integer status_code first (standard HTTP)
    for attr in ("status_code", "code"):
        val = getattr(error, attr, None)
        if isinstance(val, int) and val > 0:
            return val

    # Try string status codes (gRPC style used by google-genai SDK)
    for attr in ("status", "code", "reason"):
        val = getattr(error, attr, None)
        if isinstance(val, str):
            http_code = _GRPC_STATUS_TO_HTTP.get(val.upper())
            if http_code:
                return http_code

    # Log the error type and attributes to help debug unknown errors
    logger.debug(
        "Unknown error type %s; attrs: %s",
        type(error).__name__,
        [a for a in dir(error) if not a.startswith("_")],
    )
    return None


def _is_temporary_connectivity_failure(error: Exception) -> bool:
    """Use a transcript-only answer for transient or unclassified provider failures.

    Known client errors such as authentication, access, and quota failures keep
    their actionable messages. Unknown failures can still return a safe answer
    from retrieved transcript evidence instead of leaving the user with nothing.
    """
    status = _error_status(error)
    return status is None or 500 <= status < 600


def _safe_error_message(error: Exception) -> str:
    """Turn common Gemini failures into actions a student can understand."""
    status = _error_status(error)
    if status == 401:
        return "Gemini rejected the API key. Check GEMINI_API_KEY in backend/.env."
    if status == 403:
        return "Gemini access is not allowed for this API key or project. Check Google AI Studio."
    if status == 404:
        return "The configured Gemini model is unavailable. Set GEMINI_MODEL=gemini-3.5-flash-lite in backend/.env."
    if status == 429:
        return "Gemini's request limit was reached. Wait a few minutes and try again."
    if status is not None and 500 <= status < 600:
        return "Gemini is temporarily unavailable. Please try again shortly."
    if status is None:
        return "Could not reach Gemini. Check your internet connection and try again."
    return "Gemini could not generate an answer. Please try again."
