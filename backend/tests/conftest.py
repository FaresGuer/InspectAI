"""Keep tests independent of developer environment configuration."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Ignore the working directory's .env and remove M0 environment overrides."""
    monkeypatch.chdir(tmp_path)
    for key in ("APP_NAME", "APP_ENV", "APP_HOST", "APP_PORT", "LOG_LEVEL"):
        monkeypatch.delenv(key, raising=False)
