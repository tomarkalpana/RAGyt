from app.core.dependencies import get_settings


def test_settings_are_not_cached(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "first-key")
    assert get_settings().gemini_api_key == "first-key"

    monkeypatch.setenv("GEMINI_API_KEY", "second-key")
    assert get_settings().gemini_api_key == "second-key"
