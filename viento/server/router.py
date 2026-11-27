"""
Request Dispatcher and Model Router for Viento Gateway.

Provides Least-Active-Jobs load balancing across registered edge workers,
worker concurrency limits, in-flight job tracking, OpenAI-compatible streaming
and non-streaming execution, and bidirectional cancellation propagation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import HTTPException, Request, status

from viento.protocol.envelope import (
    CancelJobPayload,
    EmbeddingRequestPayload,
    FrameType,
    JobErrorPayload,
    JobRequestPayload,
    ProtocolEnvelope,
)
from viento.server.registry import WorkerRegistry, WorkerSession
from viento.server.streaming import format_sse_chunk, format_sse_done

logger = logging.getLogger("viento.server.router")


@dataclass
class JobContext:
    """Represents the in-flight lifecycle of an active inference request."""

    job_id: str
    request_id: str
    session_id: str
    model: str
    stream: bool
    created_at: float = field(default_factory=time.time)
    _queue_obj: Optional[asyncio.Queue[Optional[ProtocolEnvelope]]] = field(
        default=None, repr=False
    )
    _done_event_obj: Optional[asyncio.Event] = field(default=None, repr=False)

    @property
    def queue(self) -> asyncio.Queue[Optional[ProtocolEnvelope]]:
        if self._queue_obj is None:
            self._queue_obj = asyncio.Queue()
        return self._queue_obj

    @queue.setter
    def queue(self, val: Any) -> None:
        self._queue_obj = val

    @property
    def done_event(self) -> asyncio.Event:
        if self._done_event_obj is None:
            self._done_event_obj = asyncio.Event()
        return self._done_event_obj

    @done_event.setter
    def done_event(self, val: Any) -> None:
        self._done_event_obj = val

    status: str = "pending"  # pending, accepted, streaming, completed, error, cancelled
    accumulated_tokens: List[str] = field(default_factory=list)
    completion_payload: Optional[Dict[str, Any]] = None
    error_payload: Optional[Dict[str, Any]] = None


class RequestDispatcher:
    """
    Routes inference requests to active edge workers using Least-Active-Jobs policy.

    Maintains in-flight job streams, dispatches reverse tunnel frames, coordinates
    worker concurrency, and handles bidirectional cancellation propagation.
    """

    def __init__(
        self,
        registry: WorkerRegistry,
        job_timeout: float = 120.0,
    ) -> None:
        self.registry = registry
        self.job_timeout = job_timeout
        self._active_jobs: Dict[str, JobContext] = {}

    def select_worker_for_model(
        self, model_name: str, check_capacity: bool = True
    ) -> Optional[WorkerSession]:
        """
        Selects the optimal active worker advertising the requested model using
        the Least-Active-Jobs load balancing algorithm.

        Args:
            model_name: Name of model requested (supports tag normalization).
            check_capacity: If True, only returns workers with active_jobs < max_concurrency.

        Returns:
            Optimal WorkerSession, or None if no eligible/available worker.
        """
        eligible = self.registry.get_workers_for_model(model_name)
        if not eligible:
            return None

        if check_capacity:
            available = [w for w in eligible if w.active_jobs < w.max_concurrency]
            if not available:
                return None
            # Least-Active-Jobs with FIFO connected_at tie-breaker
            return min(available, key=lambda w: (w.active_jobs, w.connected_at))
        else:
            return min(eligible, key=lambda w: (w.active_jobs, w.connected_at))

    async def dispatch_chat_job(
        self,
        worker: WorkerSession,
        job_id: str,
        request_id: str,
        payload: JobRequestPayload,
    ) -> JobContext:
        """
        Registers an in-flight chat job, marks worker capacity, and transmits
        canonical JOB_REQUEST envelope over the worker's WebSocket.
        """
        job = JobContext(
            job_id=job_id,
            request_id=request_id,
            session_id=worker.session_id,
            model=payload.model,
            stream=payload.stream,
        )
        self._active_jobs[job_id] = job
        self.registry.mark_job_started(worker.session_id, job_id)

        envelope = ProtocolEnvelope(
            version="1.0",
            type=FrameType.JOB_REQUEST,
            job_id=job_id,
            request_id=request_id,
            session_id=worker.session_id,
            payload=payload.model_dump(),
        )

        try:
            await worker.send_envelope(envelope)
            logger.info(
                "Dispatched JOB_REQUEST for job_id=%s (model=%s, stream=%s) to worker=%s",
                job_id,
                payload.model,
                payload.stream,
                worker.runtime_name,
            )
            return job
        except Exception as exc:
            logger.error("Failed sending JOB_REQUEST to worker %s: %s", worker.session_id, exc)
            self._active_jobs.pop(job_id, None)
            self.registry.mark_job_completed(worker.session_id, job_id)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "error": {
                        "message": "Failed to transmit job request to worker node.",
                        "type": "server_error",
                        "param": None,
                        "code": 502,
                    }
                },
            )

    async def cleanup_job(self, job_id: str) -> None:
        """Removes job from active registry and decrements worker in-flight counter."""
        job = self._active_jobs.pop(job_id, None)
        if job:
            self.registry.mark_job_completed(job.session_id, job_id)

    async def execute_chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        request_id: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 1.0,
        stop: Optional[Any] = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Executes a non-streaming chat completion request across the worker mesh.
        Buffers TOKEN_CHUNK frames and returns standard OpenAI chat.completion JSON.
        """
        eligible = self.registry.get_workers_for_model(model)
        if not eligible:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": {
                        "message": f"No active worker available for model '{model}'.",
                        "type": "service_unavailable",
                        "param": "model",
                        "code": 503,
                    }
                },
            )

        worker = self.select_worker_for_model(model, check_capacity=True)
        if not worker:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": {
                        "message": f"All workers for model '{model}' are currently at maximum capacity.",
                        "type": "service_unavailable",
                        "param": "model",
                        "code": 503,
                    }
                },
            )

        job_id = f"chatcmpl-{uuid.uuid4().hex}"
        req_payload = JobRequestPayload(
            model=model,
            messages=[
                {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
                for m in messages
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            stream=False,
        )

        job = await self.dispatch_chat_job(worker, job_id, request_id, req_payload)

        try:
            start_wait = time.time()
            while not job.done_event.is_set():
                remaining = self.job_timeout - (time.time() - start_wait)
                if remaining <= 0:
                    raise asyncio.TimeoutError()

                try:
                    frame = await asyncio.wait_for(job.queue.get(), timeout=min(remaining, 5.0))
                except asyncio.TimeoutError:
                    continue

                if frame is None:
                    break

                if frame.type == FrameType.TOKEN_CHUNK:
                    delta = frame.payload.get("delta", "")
                    if delta:
                        job.accumulated_tokens.append(delta)
                elif frame.type == FrameType.JOB_COMPLETE:
                    job.completion_payload = frame.payload
                    break
                elif frame.type == FrameType.JOB_ERROR:
                    err_msg = frame.payload.get("error_message", "Inference runtime error")
                    err_code = frame.payload.get("error_code", "runtime_error")
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail={
                            "error": {"message": err_msg, "type": "server_error", "code": err_code}
                        },
                    )

            if job.error_payload:
                err_msg = job.error_payload.get(
                    "error_message", "Worker disconnected during inference"
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={"error": {"message": err_msg, "type": "server_error", "code": 502}},
                )

            full_content = "".join(job.accumulated_tokens)
            comp_payload = job.completion_payload or {}
            finish_reason = comp_payload.get("finish_reason", "stop")
            prompt_tokens = comp_payload.get("prompt_tokens", 0)
            completion_tokens = comp_payload.get("completion_tokens", len(job.accumulated_tokens))
            total_tokens = comp_payload.get("total_tokens", prompt_tokens + completion_tokens)

            return {
                "id": job_id,
                "object": "chat.completion",
                "created": int(job.created_at),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_content},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                },
            }

        except asyncio.TimeoutError:
            logger.warning("Job %s timed out after %.1fs", job_id, self.job_timeout)
            await self.cancel_job(job_id, reason="timeout")
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={
                    "error": {
                        "message": "Inference request timed out.",
                        "type": "timeout",
                        "code": 504,
                    }
                },
            )
        finally:
            await self.cleanup_job(job_id)

    async def stream_chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        request_id: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 1.0,
        stop: Optional[Any] = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        client_request: Optional[Request] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Streams chat completion tokens as OpenAI-compatible SSE events.
        Detects client disconnects and propagates CANCEL_JOB to edge worker.
        """
        eligible = self.registry.get_workers_for_model(model)
        if not eligible:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error": {"message": f"No active worker available for model '{model}'."}},
            )

        worker = self.select_worker_for_model(model, check_capacity=True)
        if not worker:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": {
                        "message": f"All workers for model '{model}' are currently at maximum capacity."
                    }
                },
            )

        job_id = f"chatcmpl-{uuid.uuid4().hex}"
        req_payload = JobRequestPayload(
            model=model,
            messages=[
                {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
                for m in messages
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            stream=True,
        )

        job = await self.dispatch_chat_job(worker, job_id, request_id, req_payload)

        try:
            start_wait = time.time()
            while True:
                if client_request and await client_request.is_disconnected():
                    logger.info(
                        "Client disconnected during stream for job %s. Propagating cancel.", job_id
                    )
                    await self.cancel_job(job_id, reason="client_disconnected")
                    break

                remaining = self.job_timeout - (time.time() - start_wait)
                if remaining <= 0:
                    logger.warning("Streaming job %s timed out", job_id)
                    await self.cancel_job(job_id, reason="timeout")
                    err_json = json.dumps(
                        {"error": {"message": "Streaming request timed out.", "type": "timeout"}}
                    )
                    yield f"data: {err_json}\n\n"
                    break

                try:
                    frame = await asyncio.wait_for(job.queue.get(), timeout=min(remaining, 0.5))
                except asyncio.TimeoutError:
                    continue

                if frame is None:
                    break

                if frame.type == FrameType.TOKEN_CHUNK:
                    delta = frame.payload.get("delta", "")
                    finish_reason = frame.payload.get("finish_reason")
                    yield format_sse_chunk(
                        job_id=job_id,
                        delta_content=delta,
                        model=model,
                        finish_reason=finish_reason,
                        created=int(job.created_at),
                    )
                elif frame.type == FrameType.JOB_COMPLETE:
                    finish_reason = frame.payload.get("finish_reason", "stop")
                    yield format_sse_chunk(
                        job_id=job_id,
                        delta_content="",
                        model=model,
                        finish_reason=finish_reason,
                        created=int(job.created_at),
                    )
                    yield format_sse_done()
                    break
                elif frame.type == FrameType.JOB_ERROR:
                    err_msg = frame.payload.get("error_message", "Worker runtime error")
                    err_json = json.dumps({"error": {"message": err_msg, "type": "server_error"}})
                    yield f"data: {err_json}\n\n"
                    break

        except (asyncio.CancelledError, GeneratorExit):
            logger.info(
                "Stream chat cancelled or generator closed for job %s. Propagating cancel.", job_id
            )
            await self.cancel_job(job_id, reason="client_disconnected")
            raise
        finally:
            await self.cleanup_job(job_id)

    async def execute_embedding(
        self,
        model: str,
        input_texts: List[str],
        request_id: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Routes embedding request to worker and awaits EMBEDDING_RESPONSE."""
        eligible = self.registry.get_workers_for_model(model)
        if not eligible:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": {
                        "message": f"No active worker available for model '{model}'.",
                        "type": "service_unavailable",
                        "param": "model",
                        "code": 503,
                    }
                },
            )

        worker = self.select_worker_for_model(model, check_capacity=True)
        if not worker:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": {
                        "message": f"All workers for model '{model}' are currently at maximum capacity.",
                        "type": "service_unavailable",
                        "param": "model",
                        "code": 503,
                    }
                },
            )

        job_id = f"embed-{uuid.uuid4().hex}"
        job = JobContext(
            job_id=job_id,
            request_id=request_id,
            session_id=worker.session_id,
            model=model,
            stream=False,
        )
        self._active_jobs[job_id] = job
        self.registry.mark_job_started(worker.session_id, job_id)

        envelope = ProtocolEnvelope(
            version="1.0",
            type=FrameType.EMBEDDING_REQUEST,
            job_id=job_id,
            request_id=request_id,
            session_id=worker.session_id,
            payload=EmbeddingRequestPayload(model=model, input=input_texts).model_dump(),
        )

        effective_timeout = timeout or self.job_timeout
        start_wait = time.time()
        try:
            await worker.send_envelope(envelope)

            while not job.done_event.is_set():
                remaining = effective_timeout - (time.time() - start_wait)
                if remaining <= 0:
                    raise asyncio.TimeoutError()

                try:
                    frame = await asyncio.wait_for(job.queue.get(), timeout=min(remaining, 5.0))
                except asyncio.TimeoutError:
                    continue

                if frame is None:
                    break

                if frame.type == FrameType.EMBEDDING_RESPONSE:
                    embeddings = frame.payload.get("embeddings", [])
                    prompt_tokens = frame.payload.get("prompt_tokens", 0)
                    total_tokens = frame.payload.get("total_tokens", prompt_tokens)
                    return {
                        "object": "list",
                        "data": [
                            {"object": "embedding", "index": idx, "embedding": emb}
                            for idx, emb in enumerate(embeddings)
                        ],
                        "model": model,
                        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": total_tokens},
                    }
                elif frame.type == FrameType.JOB_ERROR:
                    err_msg = frame.payload.get("error_message", "Embedding execution error")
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

            if job.error_payload:
                err_msg = job.error_payload.get(
                    "error_message", "Worker disconnected during embedding"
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

            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error": {
                        "message": "Unexpected end of embedding stream",
                        "type": "server_error",
                        "param": None,
                        "code": 500,
                    }
                },
            )

        except asyncio.TimeoutError:
            logger.warning("Embedding job %s timed out", job_id)
            await self.cancel_job(job_id, reason="timeout")
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={
                    "error": {
                        "message": "Embedding request timed out.",
                        "type": "timeout",
                        "param": None,
                        "code": 504,
                    }
                },
            )
        finally:
            await self.cleanup_job(job_id)

    async def cancel_job(self, job_id: str, reason: str = "client_disconnected") -> bool:
        """Emits CANCEL_JOB over the worker's reverse tunnel and terminates local wait."""
        job = self._active_jobs.get(job_id)
        if not job:
            return False

        worker = self.registry.get_session(job.session_id)
        if worker and worker.websocket:
            envelope = ProtocolEnvelope(
                version="1.0",
                type=FrameType.CANCEL_JOB,
                job_id=job_id,
                request_id=job.request_id,
                session_id=worker.session_id,
                payload=CancelJobPayload(reason=reason).model_dump(),
            )
            try:
                await worker.send_envelope(envelope)
                logger.info("Dispatched CANCEL_JOB for %s (reason=%s)", job_id, reason)
            except Exception as e:
                logger.warning("Failed sending CANCEL_JOB for %s: %s", job_id, e)

        job.status = "cancelled"
        job.done_event.set()
        await job.queue.put(None)
        return True

    def on_worker_disconnected(self, session_id: str) -> None:
        """Aborts all in-flight jobs associated with a dropped or evicted worker session."""
        logger.info("Aborting jobs for disconnected session %s", session_id)
        for job in list(self._active_jobs.values()):
            if job.session_id == session_id:
                job.status = "error"
                job.error_payload = {
                    "error_message": "Worker node disconnected during inference execution.",
                    "error_code": "worker_disconnected",
                }
                job.done_event.set()
                try:
                    job.queue.put_nowait(
                        ProtocolEnvelope(
                            version="1.0",
                            type=FrameType.JOB_ERROR,
                            job_id=job.job_id,
                            request_id=job.request_id,
                            session_id=job.session_id,
                            payload=JobErrorPayload(
                                error_message="Worker disconnected",
                                error_code="worker_disconnected",
                            ).model_dump(),
                        )
                    )
                except Exception:
                    pass

    # Reverse tunnel frame dispatching
    def on_frame(self, envelope: ProtocolEnvelope) -> None:
        """Delivers incoming reverse tunnel frame to corresponding in-flight job queue."""
        job_id = envelope.job_id
        if not job_id:
            return
        job = self._active_jobs.get(job_id)
        if not job:
            return

        msg_type = envelope.type
        if msg_type == FrameType.JOB_ACK:
            job.status = "accepted"
            job.queue.put_nowait(envelope)
        elif msg_type == FrameType.TOKEN_CHUNK:
            job.status = "streaming"
            job.queue.put_nowait(envelope)
        elif msg_type == FrameType.JOB_COMPLETE:
            job.status = "completed"
            job.completion_payload = envelope.payload
            job.done_event.set()
            job.queue.put_nowait(envelope)
        elif msg_type == FrameType.JOB_ERROR:
            job.status = "error"
            job.error_payload = envelope.payload
            job.done_event.set()
            job.queue.put_nowait(envelope)
        elif msg_type == FrameType.EMBEDDING_RESPONSE:
            job.status = "completed"
            job.completion_payload = envelope.payload
            job.done_event.set()
            job.queue.put_nowait(envelope)
        elif msg_type == FrameType.CANCEL_ACK:
            job.status = "cancelled"
            job.done_event.set()
            job.queue.put_nowait(envelope)

    def on_job_ack(self, job_id: Optional[str], envelope: Any) -> None:
        self.on_frame(envelope)

    def on_token_chunk(self, job_id: Optional[str], envelope: Any) -> None:
        self.on_frame(envelope)

    def on_job_complete(self, job_id: Optional[str], envelope: Any) -> None:
        self.on_frame(envelope)

    def on_job_error(self, job_id: Optional[str], envelope: Any) -> None:
        self.on_frame(envelope)

    def on_embedding_response(self, job_id: Optional[str], envelope: Any) -> None:
        self.on_frame(envelope)

    def on_cancel_ack(self, job_id: Optional[str], envelope: Any) -> None:
        self.on_frame(envelope)
