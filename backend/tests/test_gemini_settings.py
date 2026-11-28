from app.core.settings import Settings


def test_default_gemini_model_is_current_flash_model() -> None:
    assert Settings(_env_file=None).gemini_model == "gemini-3.5-flash-lite"
