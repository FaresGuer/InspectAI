"""Assemble the modular monolith's HTTP application."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from inspectai_backend.config import Settings
from inspectai_backend.health import router as health_router
from inspectai_backend.routes import router
from inspectai_backend.services import Workflows
from inspectai_backend.uploads import BodyLimit

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an application using validated configuration."""
    settings = settings if settings is not None else Settings()
    engine = create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=0,
        pool_timeout=5,
        hide_parameters=True,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        engine.dispose()

    app = FastAPI(
        title=settings.app_name, version=version("inspectai"), lifespan=lifespan
    )
    app.state.sessions = sessionmaker(engine, expire_on_commit=False)
    app.state.workflows = Workflows(settings)
    app.add_middleware(BodyLimit, file_limit=settings.max_upload_size_mb * 1024**2)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        _: Request, error: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            {
                "detail": {
                    "code": "invalid_request",
                    "message": "Request validation failed.",
                    "issues": [
                        {"location": list(item["loc"]), "type": item["type"]}
                        for item in error.errors()
                    ],
                }
            },
            status_code=422,
        )

    @app.exception_handler(SQLAlchemyError)
    async def database_unavailable(_: Request, error: SQLAlchemyError) -> JSONResponse:
        logger.error("Database operation failed (%s)", type(error).__name__)
        return JSONResponse(
            {
                "detail": {
                    "code": "database_unavailable",
                    "message": "Database unavailable.",
                }
            },
            status_code=503,
        )

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(router, prefix="/api/v1")
    return app
