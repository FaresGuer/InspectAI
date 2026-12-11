"""Validated application configuration from environment variables and .env."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """M0 settings; unrelated keys are reserved for subsequent milestones."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        str_strip_whitespace=True,
    )

    app_name: str = Field(default="InspectAI", min_length=1)
    app_env: Literal["development", "test", "production"] = "development"
    app_host: Literal["127.0.0.1", "::1", "localhost"] = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
