"""Best-effort public video metadata retrieval."""

from dataclasses import dataclass

import httpx

from app.services.youtube_url import ParsedYouTubeUrl


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    canonical_url: str
    title: str | None
    author_name: str | None
    thumbnail_url: str | None
    metadata_available: bool


def get_video_metadata(video: ParsedYouTubeUrl) -> VideoMetadata:
    """Read public oEmbed metadata without making metadata failure fatal.

    Transcript retrieval can still succeed when YouTube's metadata endpoint is
    unavailable, so callers receive a useful fallback instead of an error.
    """
    fallback = VideoMetadata(
        video_id=video.video_id,
        canonical_url=video.canonical_url,
        title=None,
        author_name=None,
        thumbnail_url=f"https://i.ytimg.com/vi/{video.video_id}/hqdefault.jpg",
        metadata_available=False,
    )

    try:
        response = httpx.get(
            "https://www.youtube.com/oembed",
            params={"url": video.canonical_url, "format": "json"},
            timeout=5.0,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return fallback

    return VideoMetadata(
        video_id=video.video_id,
        canonical_url=video.canonical_url,
        title=payload.get("title"),
        author_name=payload.get("author_name"),
        thumbnail_url=payload.get("thumbnail_url", fallback.thumbnail_url),
        metadata_available=True,
    )
