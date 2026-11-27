"""
OpenAI-Compatible Chat Completions Route for Viento Server Gateway.

Handles POST /v1/chat/completions supporting:
- OpenAI request and response schema validation
- Token bearer and ephemeral key authentication via `authenticate_request`
- Model resolution and Least-Active-Jobs load balancing via RequestDispatcher
- Real-time Server-Sent Events (SSE) streaming (`stream=True`)
- Full response aggregation with token usage statistics (`stream=False`)
- Bidirectional client disconnect and cancellation propagation
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, List, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, model_validator

from viento.protocol.envelope import JobRequestPayload
from viento.server.auth import AuthContext, authenticate_request
from viento.server.registry import WorkerRegistry
from viento.server.router import RequestDispatcher
from viento.server.streaming import (
    SSE_HEADERS,
    aggregate_chat_completion,
    sse_stream_generator,
)

logger = logging.getLogger("viento.server.routes.chat")

router = APIRouter()


class ChatMessage(BaseModel):
    """OpenAI chat message schema."""

    model_config = ConfigDict(extra="ignore")

    role: str
    content: str = ""
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request schema."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    user: Optional[str] = None

    @model_validator(mode="after")
    def resolve_max_tokens(self) -> "ChatCompletionRequest":
        """Preserve compatibility across legacy max_tokens and modern max_completion_tokens."""
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self


@router.post("/chat/completions", summary="Create chat completion")
async def create_chat_completion(
    request: Request,
    body: ChatCompletionRequest,
    auth: AuthContext = Depends(authenticate_request),
) -> Any:
    """
    Handle OpenAI chat completion request.
    Routes inference across active edge worker mesh using Least-Active-Jobs policy.
    Streams token chunks via Server-Sent Events (SSE) or aggregates JSON response.
    """
    app_state = request.app.state
    dispatcher: Optional[RequestDispatcher] = getattr(app_state, "dispatcher", None)
    registry: Optional[WorkerRegistry] = getattr(app_state, "registry", None)

    if not dispatcher or not registry:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "message": "Gateway inference dispatcher is currently unavailable.",
                    "type": "service_unavailable",
                    "param": None,
                    "code": 503,
                }
            },
        )

    # Model resolution and worker availability check
    eligible = registry.get_workers_for_model(body.model)
    if not eligible:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "message": f"No active worker available for model '{body.model}'.",
                    "type": "service_unavailable",
                    "param": "model",
                    "code": 503,
                }
            },
        )

    # Least-active-jobs selection with capacity enforcement
    worker = dispatcher.select_worker_for_model(body.model, check_capacity=True)
    if not worker:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "message": f"All workers for model '{body.model}' are currently at maximum capacity.",
                    "type": "service_unavailable",
                    "param": "model",
                    "code": 503,
                }
            },
        )

    # Request and job identifiers
    job_id = f"chatcmpl_{uuid.uuid4().hex[:12]}"
    request_id = getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:12]}"

    # Wire protocol job payload
    sanitized_messages = [{"role": str(m.role), "content": str(m.content)} for m in body.messages]
    job_payload = JobRequestPayload(
        model=body.model,
        messages=sanitized_messages,
        temperature=float(body.temperature) if body.temperature is not None else 0.7,
        max_tokens=int(body.max_tokens) if body.max_tokens is not None else 512,
        top_p=float(body.top_p) if body.top_p is not None else 1.0,
        stop=body.stop,
        presence_penalty=float(body.presence_penalty) if body.presence_penalty is not None else 0.0,
        frequency_penalty=(
            float(body.frequency_penalty) if body.frequency_penalty is not None else 0.0
        ),
        user=body.user,
        stream=bool(body.stream),
    )

    # Dispatch job to edge worker via WebSocket
    job_ctx = await dispatcher.dispatch_chat_job(
        worker=worker,
        job_id=job_id,
        request_id=request_id,
        payload=job_payload,
    )

    # Handle streaming vs non-streaming response
    if body.stream:
        generator = sse_stream_generator(
            job=job_ctx,
            dispatcher=dispatcher,
            client_request=request,
            timeout=dispatcher.job_timeout,
        )
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )
    else:
        completion_response = await aggregate_chat_completion(
            job=job_ctx,
            dispatcher=dispatcher,
            client_request=request,
            timeout=dispatcher.job_timeout,
        )
        return JSONResponse(content=completion_response)
