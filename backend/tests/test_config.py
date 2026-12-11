"""Validate defaults, configuration precedence, and invalid startup inputs."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from inspectai_backend.config import Settings
from inspectai_backend.main import create_app


def test_defaults() -> None:
    settings = Settings()

    assert settings.app_name == "InspectAI"
    assert settings.app_env == "development"
    assert settings.app_host == "127.0.0.1"
    assert settings.app_port == 8000
    assert settings.log_level == "INFO"


def test_example_environment(pytestconfig: pytest.Config) -> None:
    example = pytestconfig.rootpath / ".env.example"
    Path(".env").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")

    settings = Settings()

    assert settings.app_host == "127.0.0.1"
    assert settings.app_port == 8000
    assert settings.app_name == "InspectAI"


def test_dotenv_and_environment_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text(
        "APP_NAME=Local InspectAI\nAPP_PORT=8123\nPOSTGRES_PASSWORD=unused\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_PORT", "8124")

    settings = Settings()

    assert settings.app_name == "Local InspectAI"
    assert settings.app_port == 8124
    assert create_app(settings).title == "Local InspectAI"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("APP_PORT", "0"),
        ("APP_PORT", "65536"),
        ("APP_PORT", "not-a-port"),
        ("APP_NAME", "  "),
        ("APP_ENV", "unknown"),
        ("APP_HOST", "0.0.0.0"),
        ("APP_HOST", "::"),
        ("LOG_LEVEL", "VERBOSE"),
    ],
)
def test_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)

    with pytest.raises(ValidationError):
        create_app()


@pytest.mark.parametrize("port", [1, 65535])
def test_valid_port_boundaries(monkeypatch: pytest.MonkeyPatch, port: int) -> None:
    monkeypatch.setenv("APP_PORT", str(port))

    assert Settings().app_port == port
