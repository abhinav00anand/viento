"""
FastAPI Server Gateway Application Factory and Lifecycle Supervisor.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

# Workaround for Python 3.14 Windows ujson DLL load edge case
try:
    import ujson  # noqa: F401
except (ImportError, Exception):
    sys.modules["ujson"] = None

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from viento.server.auth import EphemeralTokenStore
from viento.server.config import ServerConfig
from viento.server.errors import format_openai_error
from viento.server.registry import WorkerRegistry
from viento.server.router import RequestDispatcher
from viento.server.routes.chat import router as chat_router
from viento.server.routes.embeddings import router as embeddings_router
from viento.server.routes.health import router as health_router
from viento.server.routes.models import router as models_router
from viento.server.routes.ws import router as ws_router

logger = logging.getLogger("viento.server")


async def _heartbeat_reaper_loop(
    registry: WorkerRegistry,
    auth_store: EphemeralTokenStore,
    timeout_seconds: float,
) -> None:
    """
    Background watchdog periodically evicting silent worker nodes exceeding the heartbeat deadline.
    """
    check_interval = max(2.0, min(5.0, timeout_seconds / 3.0))
    while True:
        try:
            await asyncio.sleep(check_interval)
            evicted_sessions = await registry.reap_stale_workers(timeout_seconds)
            for sess_id in evicted_sessions:
                await auth_store.revoke_session(sess_id)
                logger.warning(
                    "Evicted inactive worker session %s (silent > %.1fs)",
                    sess_id,
                    timeout_seconds,
                )
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("Error in heartbeat reaper loop: %s", e)


async def _token_cleanup_loop(auth_store: EphemeralTokenStore) -> None:
    """Background task periodically purging expired ephemeral API keys."""
    while True:
        try:
            await asyncio.sleep(60.0)
            pruned = await auth_store.cleanup_expired()
            if pruned > 0:
                logger.debug("Pruned %d expired ephemeral tokens", pruned)
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("Error in token cleanup loop: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle context manager initializing gateway registry, auth store,
    request dispatcher, and background supervision tasks.
    """
    config: ServerConfig = getattr(app.state, "config", None) or ServerConfig()
    app.state.config = config

    # Initialize subcomponents
    registry = WorkerRegistry(
        heartbeat_timeout_seconds=config.heartbeat_timeout_seconds,
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
    )
    auth_store = EphemeralTokenStore()
    dispatcher = RequestDispatcher(registry=registry, job_timeout=config.job_timeout)

    app.state.registry = registry
    app.state.auth_store = auth_store
    app.state.dispatcher = dispatcher
    app.state.is_ready = True
    app.state.start_time = time.time()

    # Start background reaper tasks
    reaper_task = asyncio.create_task(
        _heartbeat_reaper_loop(registry, auth_store, config.heartbeat_timeout_seconds),
        name="viento_heartbeat_reaper",
    )
    token_task = asyncio.create_task(
        _token_cleanup_loop(auth_store),
        name="viento_token_cleanup",
    )
    app.state.background_tasks = [reaper_task, token_task]

    logger.info(
        "Viento Server Gateway initialized successfully (host=%s, port=%d)",
        config.host,
        config.port,
    )

    try:
        yield
    finally:
        logger.info("Viento Server Gateway shutting down...")
        app.state.is_ready = False

        # Cancel background tasks
        for task in app.state.background_tasks:
            task.cancel()
        await asyncio.gather(*app.state.background_tasks, return_exceptions=True)

        # Close all active worker WebSocket reverse tunnels
        await registry.close_all_sessions(reason="Gateway shutdown", close_code=1001)
        logger.info("Viento Server Gateway shutdown complete.")


def create_app(config: Optional[ServerConfig] = None) -> FastAPI:
    """
    FastAPI Application Factory for Viento Server Gateway.
    """
    cfg = config or ServerConfig()

    app = FastAPI(
        title="Viento Server Gateway",
        description="Distributed AI Inference Gateway and Reverse Tunnel Mesh",
        version="0.4.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.config = cfg

    # 1. CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. Request Timing & Logging Middleware
    @app.middleware("http")
    async def request_timing_and_logging_middleware(request: Request, call_next):
        start_time = time.perf_counter()
        request_id = request.headers.get("X-Request-ID", f"req_{uuid.uuid4().hex[:12]}")
        request.state.request_id = request_id

        try:
            response = await call_next(request)
        except Exception as exc:
            duration = time.perf_counter() - start_time
            logger.exception(
                "Unhandled exception on %s %s [%.4fs]: %s",
                request.method,
                request.url.path,
                duration,
                exc,
            )
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": {
                        "message": "Internal server error occurred.",
                        "type": "server_error",
                        "param": None,
                        "code": 500,
                    }
                },
                headers={"X-Response-Time": f"{duration:.4f}s", "X-Request-ID": request_id},
            )

        duration = time.perf_counter() - start_time
        response.headers["X-Response-Time"] = f"{duration:.4f}s"
        response.headers["X-Request-ID"] = request_id
        return response

    # 3. Standardized Exception Handlers (OpenAI Format)
    @app.exception_handler(HTTPException)
    async def fastapi_http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """Handles FastAPI HTTPExceptions ensuring OpenAI error envelope structure."""
        detail = exc.detail
        if isinstance(detail, dict) and "error" in detail:
            content = detail
            if isinstance(content.get("error"), dict) and "param" not in content["error"]:
                content["error"]["param"] = None
        else:
            content = format_openai_error(
                status_code=exc.status_code,
                message=str(detail),
            )
        return JSONResponse(
            status_code=exc.status_code,
            content=content,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(StarletteHTTPException)
    async def starlette_http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        """
        Intercepts internal Starlette HTTP exceptions (404 Not Found on unknown paths,
        405 Method Not Allowed) to guarantee standard OpenAI JSON error output.
        """
        detail = exc.detail
        if isinstance(detail, dict) and "error" in detail:
            content = detail
        else:
            code_str = "not_found" if exc.status_code == 404 else "method_not_allowed"
            content = format_openai_error(
                status_code=exc.status_code,
                message=str(detail),
                param=None,
                code=code_str,
            )
        return JSONResponse(
            status_code=exc.status_code,
            content=content,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """
        Maps FastAPI/Pydantic validation errors into standard OpenAI invalid_request_error.
        """
        errors = exc.errors()
        if errors:
            first_err = errors[0]
            msg = first_err.get("msg", "Validation error")
            loc_parts = [
                str(x) for x in first_err.get("loc", []) if x not in ("body", "query", "path")
            ]
            param = ".".join(loc_parts) if loc_parts else None
        else:
            msg = "Invalid request payload."
            param = None

        content = format_openai_error(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            message=msg,
            error_type="invalid_request_error",
            param=param,
            code="validation_error",
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=content,
        )

    @app.exception_handler(Exception)
    async def global_unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Global fallback for unexpected unhandled runtime exceptions."""
        logger.exception("Unhandled gateway exception on %s: %s", request.url.path, exc)
        content = format_openai_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            message="Internal server error occurred.",
            error_type="server_error",
            param=None,
            code="internal_server_error",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=content,
        )

    # 4. Route Registration
    app.include_router(health_router, tags=["Health Probes"])
    app.include_router(ws_router, tags=["Reverse Tunnel"])
    app.include_router(models_router, prefix="/v1", tags=["Models"])
    app.include_router(chat_router, prefix="/v1", tags=["Chat Completions"])
    app.include_router(embeddings_router, prefix="/v1", tags=["Embeddings"])

    return app
