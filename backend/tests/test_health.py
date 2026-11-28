from app.main import health_check


def test_health_check_returns_ok() -> None:
    response = health_check()

    assert response == {"status": "ok"}
