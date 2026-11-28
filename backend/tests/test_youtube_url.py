import pytest

from app.services.youtube_url import InvalidYouTubeUrlError, parse_youtube_url


@pytest.mark.parametrize(
    ("url", "video_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_parse_youtube_url_accepts_supported_formats(url: str, video_id: str) -> None:
    parsed = parse_youtube_url(url)

    assert parsed.video_id == video_id
    assert parsed.canonical_url == f"https://www.youtube.com/watch?v={video_id}"


@pytest.mark.parametrize(
    "url",
    [
        "not a url",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=too-short",
        "https://youtube.com/channel/UC123456789",
    ],
)
def test_parse_youtube_url_rejects_invalid_urls(url: str) -> None:
    with pytest.raises(InvalidYouTubeUrlError):
        parse_youtube_url(url)
