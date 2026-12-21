"""Validated application configuration from environment variables and .env."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """API, persistence, and inspection storage configuration."""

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
    postgres_host: str = Field("localhost", min_length=1)
    postgres_port: int = Field(5432, ge=1, le=65535)
    postgres_db: str = Field("inspectai", min_length=1)
    postgres_user: str = Field("inspectai", min_length=1)
    postgres_password: SecretStr = Field(default_factory=lambda: SecretStr(""))
    postgres_sslmode: Literal[
        "disable", "allow", "prefer", "require", "verify-ca", "verify-full"
    ] = "prefer"
    postgres_sslrootcert: Path | None = None
    upload_dir: Path = Path("uploads")
    max_upload_size_mb: int = Field(20, ge=1, le=50)
    max_image_pixels: int = Field(12_000_000, ge=1, le=24_000_000)
    ml_artifact_dir: Path = Path("artifacts/m2/patchcore-v1")
    ml_board_models_dir: Path | None = None
    ml_screening_dir: Path = Path("artifacts/screening/v1/all")
    ml_solder_dir: Path = Path("artifacts/screening/v3-20/all")
    ml_device: Literal["auto", "cpu", "cuda"] = "auto"
    api_qdrant_path: Path = Path("artifacts/m5/qdrant")

    @property
    def database_url(self) -> URL:
        """Construct a psycopg URL without exposing credentials in logs."""
        query = {"sslmode": self.postgres_sslmode, "connect_timeout": "5"}
        if self.postgres_sslrootcert is not None:
            query["sslrootcert"] = str(self.postgres_sslrootcert)
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
            query=query,
        )
