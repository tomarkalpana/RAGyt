"""Coordinate chunking, embedding, and persistence for one transcript."""

import re

from app.services.chunking_service import TranscriptChunk, chunk_transcript
from app.services.embedding_service import EmbeddingProvider
from app.services.question_intent import is_overview_question
from app.services.transcript_service import TranscriptSegment
from app.services.vector_store import ChromaTranscriptStore, RetrievedChunk


def index_transcript(
    video_id: str,
    segments: list[TranscriptSegment],
    embedding_provider: EmbeddingProvider,
    store: ChromaTranscriptStore,
) -> list[TranscriptChunk]:
    """Chunk a transcript, embed it, and replace that video's stored vectors."""
    chunks = chunk_transcript(segments)
    if not chunks:
        raise ValueError("The transcript does not contain text that can be indexed.")

    embeddings = embedding_provider.embed_documents([chunk.text for chunk in chunks])
    store.replace_video_chunks(video_id, chunks, embeddings)
    return chunks


def search_transcript(
    video_id: str,
    question: str,
    top_k: int,
    embedding_provider: EmbeddingProvider,
    store: ChromaTranscriptStore,
) -> list[RetrievedChunk]:
    """Retrieve evidence using semantic or chronological search as appropriate."""
    if is_overview_question(question):
        # Broad summaries need coverage across the whole timeline, not only
        # chunks semantically close to the wording of the question.
        return store.get_chunks_across_video(video_id, limit=max(top_k, 16))

    if _needs_chronological_context(question):
        # A request for every item in a numbered list needs a wider source
        # window than an ordinary "first three" question. The store returns
        # fewer chunks when the video is shorter than this upper bound.
        ordered_limit = max(top_k, 40) if _needs_full_list_context(question) else top_k
        return store.get_chunks_in_order(video_id, limit=ordered_limit)

    query_embedding = embedding_provider.embed_query(question)
    return store.search(video_id, query_embedding, top_k=top_k)


def _needs_chronological_context(question: str) -> bool:
    """Identify questions whose meaning depends on a video's original order."""
    normalized_question = question.lower()
    patterns = (
        r"\bfirst\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
        r"\blist\s+(?:the\s+)?(?:first|all)\b",
        r"\ball\s+\d+\s+(?:things|items|points|tips)\b",
    )
    return any(re.search(pattern, normalized_question) for pattern in patterns)


def _needs_full_list_context(question: str) -> bool:
    """Detect requests that explicitly ask for every item in a numbered list."""
    return bool(
        re.search(
            r"\b(?:all|every)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
            r"(?:things|items|points|tips)\b",
            question.lower(),
        )
    )
