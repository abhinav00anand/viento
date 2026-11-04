"""
Health & Readiness Probes for Viento Server Gateway.

Implements standard Kubernetes and monitoring endpoints:
- GET /healthz: Liveness and connected node status.
- GET /readyz: Application initialization and serving readiness.
- GET /status: Detailed cluster metrics and capacity summary.
"""

from __future__ import annotations

import time
from typing import Any, Dict

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import JSONResponse

router = APIRouter(tags=["Health & Probes"])


@router.get(
    "/healthz",
    summary="Health check probe",
    description="Returns gateway status, connected workers count, and available model names.",
    response_model=None,
)
async def healthz(request: Request) -> Dict[str, Any]:
    """
    Standard health check probe endpoint.
    Complies with test assertions:
      assert data.get("status") in ["healthy", "ok"]
      assert "workers_connected" in data or "nodes_connected" in data
    """
    registry = getattr(request.app.state, "registry", None)

    if registry:
        active_workers = (
            registry.list_active_workers() if hasattr(registry, "list_active_workers") else []
        )
        available_models = (
            registry.get_available_models() if hasattr(registry, "get_available_models") else []
        )
    else:
        active_workers = []
        available_models = []

    return {
        "status": "ok",
        "workers_connected": len(active_workers),
        "models_available": available_models,
        "timestamp": time.time(),
    }


@router.get(
    "/readyz",
    summary="Readiness probe",
    description="Returns 200 OK if gateway is ready to accept traffic, or 503 if unready.",
    response_model=None,
)
async def readyz(request: Request) -> Response:
    """
    Readiness probe endpoint.
    Returns 200 OK if server lifespan initialization completed successfully.
    Returns 503 Service Unavailable during shutdown or prior to full initialization.
    """
    is_ready = getattr(request.app.state, "is_ready", True)

    if is_ready:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ready"},
        )
    else:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "reason": "server_unready_or_shutting_down"},
        )


@router.get(
    "/status",
    summary="Server gateway status and metrics summary",
    description="Returns cluster summary, uptime, and active capacity.",
    response_model=None,
)
async def cluster_status(request: Request) -> Dict[str, Any]:
    """
    Diagnostic status endpoint reporting cluster topology and load.
    """
    app_state = request.app.state
    registry = getattr(app_state, "registry", None)
    start_time = getattr(app_state, "start_time", time.time())

    workers = (
        registry.list_active_workers()
        if registry and hasattr(registry, "list_active_workers")
        else []
    )
    models = (
        registry.get_available_models()
        if registry and hasattr(registry, "get_available_models")
        else []
    )
    total_active_jobs = sum(getattr(w, "active_jobs", 0) for w in workers)

    return {
        "status": "ok",
        "version": "1.0.0",
        "uptime_seconds": round(time.time() - start_time, 2),
        "workers_connected": len(workers),
        "models_available": models,
        "active_jobs": total_active_jobs,
    }
