"""Safe parsing and validation of supported YouTube video URLs."""

from dataclasses import dataclass
import re
from urllib.parse import parse_qs, urlparse


VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "youtube-nocookie.com"}
YOUTUBE_SUBDOMAINS = {"www.youtube.com", "m.youtube.com", "music.youtube.com"}


class InvalidYouTubeUrlError(ValueError):
    """Raised when a URL cannot safely identify a YouTube video."""


@dataclass(frozen=True)
class ParsedYouTubeUrl:
    """The validated identifier and normalized URL used by later services."""

    video_id: str
    canonical_url: str


def parse_youtube_url(raw_url: str) -> ParsedYouTubeUrl:
    """Extract a standard 11-character video ID from a supported YouTube URL."""
    url = raw_url.strip()
    parsed = urlparse(url)

    if parsed.scheme not in {"http", "https"}:
        raise InvalidYouTubeUrlError("Use a full http:// or https:// YouTube video URL.")

    hostname = (parsed.hostname or "").lower()
    if hostname == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif hostname in YOUTUBE_HOSTS | YOUTUBE_SUBDOMAINS:
        path_parts = [part for part in parsed.path.split("/") if part]
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "embed", "live"}:
            video_id = path_parts[1]
        else:
            video_id = ""
    else:
        raise InvalidYouTubeUrlError("The URL must be from youtube.com or youtu.be.")

    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise InvalidYouTubeUrlError("This URL does not contain a valid YouTube video ID.")

    return ParsedYouTubeUrl(
        video_id=video_id,
        canonical_url=f"https://www.youtube.com/watch?v={video_id}",
    )
