"""Health check endpoints.

``GET /api/v1/health`` is the liveness probe — returns 200 whenever the
process is running.  Docker Compose and Kubernetes health checks should
target this endpoint.
"""
from __future__ import annotations

from fastapi import APIRouter

from src.api.schemas import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Returns 200 OK when the service process is running.",
)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")
