"""HTTP liveness contract, independent of optional external services."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Indicate that the API can serve requests, without claiming readiness."""

    status: Literal["ok"] = "ok"


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return API liveness without querying models, databases, or LLMs."""
    return HealthResponse()
