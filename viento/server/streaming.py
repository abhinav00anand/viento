"""
Server-Sent Events (SSE) Streaming Engine & Response Aggregation for Viento Gateway.

Provides:
- OpenAI-compatible `chat.completion.chunk` SSE event formatting
- `data: [DONE]\n\n` terminal stream delimiter
- Asynchronous SSE generator with bidirectional client abort detection
- Non-streaming response aggregation with token usage computation
- Proper proxy-buffering disabling headers (X-Accel-Buffering: no)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Union

from fastapi import HTTPException, Request, status

from viento.protocol.envelope import FrameType

logger = logging.getLogger("viento.server.streaming")

# Standard SSE HTTP Response Headers
SSE_HEADERS: Dict[str, str] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "Content-Type": "text/event-stream; charset=utf-8",
    "X-Accel-Buffering": "no",
}


def format_sse_chunk(
    job_id: str,
    delta_content: str,
    model: str = "llama3:latest",
    finish_reason: Optional[str] = None,
    created: Optional[int] = None,
) -> str:
    """
    Formats a single token delta into an OpenAI chat.completion.chunk Server-Sent Event line.
    """
    chunk_payload = {
        "id": job_id,
        "object": "chat.completion.chunk",
        "created": created if created is not None else int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": delta_content} if delta_content else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk_payload, ensure_ascii=False)}\n\n"


def format_sse_done() -> str:
    """Returns standard OpenAI terminal SSE data marker."""
    return "data: [DONE]\n\n"


def format_sse_error(
    message: str,
    error_type: str = "server_error",
    code: Optional[Union[str, int]] = None,
) -> str:
    """Formats an OpenAI-compliant error payload as an SSE data frame."""
    err_payload = {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }
    return f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"


async def sse_stream_generator(
    job: Any,
    dispatcher: Any,
    client_request: Optional[Request] = None,
    timeout: float = 120.0,
) -> AsyncGenerator[str, None]:
    """
    Asynchronous Server-Sent Events generator yielding OpenAI-compatible
    `chat.completion.chunk` event streams.

    Monitors client disconnects via `client_request.is_disconnected()`. Upon detecting
    client abort, dispatches CANCEL_JOB to edge worker and halts execution cleanly.
    """
    start_time = time.time()
    try:
        while True:
            # 1. Periodic Client Disconnect Detection
            if client_request is not None and await client_request.is_disconnected():
                logger.info(
                    "Client disconnected during streaming for job %s. Propagating CANCEL_JOB.",
                    job.job_id,
                )
                await dispatcher.cancel_job(job.job_id, reason="client_disconnected")
                break

            # 2. Overall Inactivity / Execution Timeout Check
            elapsed = time.time() - start_time
            remaining = timeout - elapsed
            if remaining <= 0:
                logger.warning("Streaming job %s timed out after %.1fs", job.job_id, timeout)
                await dispatcher.cancel_job(job.job_id, reason="timeout")
                yield format_sse_error("Inference request timed out.", "timeout", 504)
                yield format_sse_done()
                break

            # 3. Pull Frame with Bounded Polling Interval
            try:
                frame = await asyncio.wait_for(job.queue.get(), timeout=min(remaining, 0.5))
            except asyncio.TimeoutError:
                continue

            if frame is None:
                # Terminal sentinel or job cancelled
                break

            # 4. Handle Wire Frame Types
            if frame.type == FrameType.TOKEN_CHUNK:
                delta = frame.payload.get("delta", "")
                finish_reason = frame.payload.get("finish_reason")
                yield format_sse_chunk(
                    job_id=job.job_id,
                    delta_content=delta,
                    model=job.model,
                    finish_reason=finish_reason,
                    created=int(job.created_at),
                )

            elif frame.type == FrameType.JOB_COMPLETE:
                finish_reason = frame.payload.get("finish_reason", "stop")
                yield format_sse_chunk(
                    job_id=job.job_id,
                    delta_content="",
                    model=job.model,
                    finish_reason=finish_reason,
                    created=int(job.created_at),
                )
                yield format_sse_done()
                break

            elif frame.type == FrameType.JOB_ERROR:
                err_msg = frame.payload.get("error_message", "Worker runtime error")
                err_code = frame.payload.get("error_code", "runtime_error")
                yield format_sse_error(err_msg, "server_error", err_code)
                yield format_sse_done()
                break

            elif frame.type == FrameType.CANCEL_ACK:
                logger.debug("Received CANCEL_ACK during stream for job %s", job.job_id)
                break

    except (asyncio.CancelledError, GeneratorExit):
        logger.info(
            "Streaming task cancelled or generator closed for job %s. Propagating CANCEL_JOB.",
            job.job_id,
        )
        await dispatcher.cancel_job(job.job_id, reason="client_disconnected")
        raise
    except Exception as exc:
        logger.exception(
            "Unexpected error in SSE streaming generator for job %s: %s", job.job_id, exc
        )
        try:
            await dispatcher.cancel_job(job.job_id, reason="internal_error")
        except Exception:
            pass
        yield format_sse_error("Internal streaming error occurred.", "server_error", 500)
        yield format_sse_done()
    finally:
        await dispatcher.cleanup_job(job.job_id)


async def aggregate_chat_completion(
    job: Any,
    dispatcher: Any,
    client_request: Optional[Request] = None,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """
    Buffers TOKEN_CHUNK frames and aggregates full response on JOB_COMPLETE,
    returning a standard OpenAI chat.completion JSON object.

    Monitors client aborts and dispatches CANCEL_JOB if client disconnects while waiting.
    """
    start_time = time.time()
    accumulated_tokens: List[str] = []

    try:
        while True:
            # 1. Periodic Client Disconnect Detection
            if client_request is not None and await client_request.is_disconnected():
                logger.info(
                    "Client disconnected during non-streaming request for job %s. Propagating CANCEL_JOB.",
                    job.job_id,
                )
                await dispatcher.cancel_job(job.job_id, reason="client_disconnected")
                raise HTTPException(
                    status_code=499,
                    detail={
                        "error": {
                            "message": "Client closed request.",
                            "type": "client_error",
                            "param": None,
                            "code": 499,
                        }
                    },
                )

            # 2. Timeout Check
            elapsed = time.time() - start_time
            remaining = timeout - elapsed
            if remaining <= 0:
                logger.warning("Job %s timed out after %.1fs", job.job_id, timeout)
                await dispatcher.cancel_job(job.job_id, reason="timeout")
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail={
                        "error": {
                            "message": "Inference request timed out.",
                            "type": "timeout",
                            "param": None,
                            "code": 504,
                        }
                    },
                )

            # 3. Pull Frame with Bounded Polling Interval
            try:
                frame = await asyncio.wait_for(job.queue.get(), timeout=min(remaining, 0.5))
            except asyncio.TimeoutError:
                continue

            if frame is None:
                # Disconnect / sentinel
                err_msg = (job.error_payload or {}).get(
                    "error_message", "Worker disconnected during inference."
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={
                        "error": {
                            "message": err_msg,
                            "type": "server_error",
                            "param": None,
                            "code": 502,
                        }
                    },
                )

            if frame.type == FrameType.TOKEN_CHUNK:
                delta = frame.payload.get("delta", "")
                if delta:
                    accumulated_tokens.append(delta)

            elif frame.type == FrameType.JOB_COMPLETE:
                comp_payload = frame.payload or {}
                finish_reason = comp_payload.get("finish_reason", "stop")
                prompt_tokens = comp_payload.get("prompt_tokens", 0)
                completion_tokens = comp_payload.get("completion_tokens", len(accumulated_tokens))
                total_tokens = comp_payload.get("total_tokens", prompt_tokens + completion_tokens)

                full_content = "".join(accumulated_tokens)
                return {
                    "id": job.job_id,
                    "object": "chat.completion",
                    "created": int(job.created_at),
                    "model": job.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": full_content,
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                    },
                }

            elif frame.type == FrameType.JOB_ERROR:
                err_msg = frame.payload.get("error_message", "Inference execution error")
                err_code = frame.payload.get("error_code", "runtime_error")
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={
                        "error": {
                            "message": err_msg,
                            "type": "server_error",
                            "param": None,
                            "code": err_code,
                        }
                    },
                )

            elif frame.type == FrameType.CANCEL_ACK:
                raise HTTPException(
                    status_code=499,
                    detail={
                        "error": {
                            "message": "Job cancelled.",
                            "type": "client_error",
                            "param": None,
                            "code": 499,
                        }
                    },
                )

    except (asyncio.CancelledError, GeneratorExit):
        logger.info("Task cancelled for job %s. Propagating CANCEL_JOB.", job.job_id)
        await dispatcher.cancel_job(job.job_id, reason="client_disconnected")
        raise
    finally:
        await dispatcher.cleanup_job(job.job_id)
