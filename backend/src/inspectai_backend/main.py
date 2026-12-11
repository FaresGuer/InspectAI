"""Assemble the modular monolith's HTTP application."""

from importlib.metadata import version

from fastapi import FastAPI

from inspectai_backend.config import Settings
from inspectai_backend.health import router as health_router


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an application using validated configuration."""
    settings = settings if settings is not None else Settings()
    app = FastAPI(title=settings.app_name, version=version("inspectai"))
    app.include_router(health_router, prefix="/api/v1")
    return app
