"""
Adversarial REST & Server-Sent Events (SSE) Stress Suite.

REST and Server-Sent Events (SSE) integration test suite:
1. High-frequency concurrent chat completions (streaming and non-streaming) under LAJ load balancing.
2. SSE stream verification: chunk syntax (data: {json}\\n\\n), terminal data: [DONE]\\n\\n, headers.
3. Client disconnect / abort: propagation of CANCEL_JOB to edge worker, zero orphaned jobs or leaks.
4. Embeddings endpoint stress: single string vs multi-string arrays, 2D float formatting, validation errors.
5. Models endpoint stress: GET /v1/models, GET /v1/models/{model:path}, tag normalization (llama3 <-> llama3:latest), 404s.
6. OpenAI error envelopes: strict structure {"error": {"message": ..., "type": ..., "param": ..., "code": ...}} across 400, 401, 404, 405, 422, 502, 503, 504.
7. Parameter alias validation: verification of max_tokens vs max_completion_tokens.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Any, Dict, List, Optional

# Windows Python 3.14 ujson DLL workaround
try:
    import ujson  # noqa: F401
except (ImportError, Exception):
    sys.modules["ujson"] = None

import httpx
import pytest
from pydantic import SecretStr

from viento.protocol.envelope import (
    FrameType,
    HardwareSpecs,
    ModelInfo,
    ProtocolEnvelope,
)
from viento.server.app import create_app
from viento.server.config import ServerConfig
from viento.server.registry import SessionState, WorkerRegistry, WorkerSession
from viento.server.router import JobContext, RequestDispatcher
from viento.server.streaming import (
    sse_stream_generator,
)

# =============================================================================
# Adversarial Test Doubles
# =============================================================================


class AutoRespondingMockWebSocket:
    """
    Mock WebSocket reverse tunnel that records all transmitted envelopes and can
    automatically respond to inference jobs with realistic token chunks, completions,
    or simulated failures.
    """

    def __init__(
        self,
        dispatcher: Optional[RequestDispatcher] = None,
        auto_respond: bool = True,
        chunks_to_send: Optional[List[str]] = None,
        job_error_to_send: Optional[Dict[str, str]] = None,
        delay_per_chunk: float = 0.01,
        simulate_timeout: bool = False,
    ) -> None:
        self.dispatcher = dispatcher
        self.auto_respond = auto_respond
        self.chunks_to_send = (
            chunks_to_send if chunks_to_send is not None else ["Hello", " world", "!"]
        )
        self.job_error_to_send = job_error_to_send
        self.delay_per_chunk = delay_per_chunk
        self.simulate_timeout = simulate_timeout

        self.sent_messages: List[str] = []
        self.sent_envelopes: List[ProtocolEnvelope] = []
        self.cancelled_jobs: List[str] = []
        self.closed: bool = False
        self._lock: Optional[asyncio.Lock] = None

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True

    async def send_text(self, text: str) -> None:
        if self.closed:
            raise RuntimeError("WebSocket is closed")

        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            self.sent_messages.append(text)
            env = ProtocolEnvelope.from_json(text)
            self.sent_envelopes.append(env)

        if env.type == FrameType.CANCEL_JOB:
            self.cancelled_jobs.append(env.job_id)
            if self.dispatcher:
                ack = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.CANCEL_ACK,
                    job_id=env.job_id,
                    request_id=env.request_id,
                    session_id=env.session_id,
                    payload={"status": "cancelled"},
                )
                self.dispatcher.on_frame(ack)

        elif env.type == FrameType.JOB_REQUEST and self.auto_respond and self.dispatcher:
            if not self.simulate_timeout:
                asyncio.create_task(self._respond_chat(env))

        elif env.type == FrameType.EMBEDDING_REQUEST and self.auto_respond and self.dispatcher:
            if not self.simulate_timeout:
                asyncio.create_task(self._respond_embedding(env))

    async def _respond_chat(self, env: ProtocolEnvelope) -> None:
        if self.delay_per_chunk > 0:
            await asyncio.sleep(self.delay_per_chunk)

        job_id = env.job_id
        req_id = env.request_id
        sess_id = env.session_id

        # 1. JOB_ACK
        self.dispatcher.on_frame(
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.JOB_ACK,
                job_id=job_id,
                request_id=req_id,
                session_id=sess_id,
                payload={"status": "accepted", "queue_position": 0},
            )
        )

        if self.job_error_to_send:
            if self.delay_per_chunk > 0:
                await asyncio.sleep(self.delay_per_chunk)
            self.dispatcher.on_frame(
                ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.JOB_ERROR,
                    job_id=job_id,
                    request_id=req_id,
                    session_id=sess_id,
                    payload=self.job_error_to_send,
                )
            )
            return

        # 2. TOKEN_CHUNK frames
        for idx, token in enumerate(self.chunks_to_send):
            if job_id in self.cancelled_jobs:
                return
            if self.delay_per_chunk > 0:
                await asyncio.sleep(self.delay_per_chunk)
            self.dispatcher.on_frame(
                ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.TOKEN_CHUNK,
                    job_id=job_id,
                    request_id=req_id,
                    session_id=sess_id,
                    payload={"delta": token, "index": idx},
                )
            )

        # 3. JOB_COMPLETE
        if job_id in self.cancelled_jobs:
            return
        if self.delay_per_chunk > 0:
            await asyncio.sleep(self.delay_per_chunk)
        self.dispatcher.on_frame(
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.JOB_COMPLETE,
                job_id=job_id,
                request_id=req_id,
                session_id=sess_id,
                payload={
                    "finish_reason": "stop",
                    "prompt_tokens": 10,
                    "completion_tokens": len(self.chunks_to_send),
                    "total_tokens": 10 + len(self.chunks_to_send),
                },
            )
        )

    async def _respond_embedding(self, env: ProtocolEnvelope) -> None:
        if self.delay_per_chunk > 0:
            await asyncio.sleep(self.delay_per_chunk)

        if self.job_error_to_send:
            self.dispatcher.on_frame(
                ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.JOB_ERROR,
                    job_id=env.job_id,
                    request_id=env.request_id,
                    session_id=env.session_id,
                    payload=self.job_error_to_send,
                )
            )
            return

        inputs = env.payload.get("input", [])
        vecs = [[0.05 * (i + 1), 0.1 * (i + 1), 0.15 * (i + 1)] for i in range(len(inputs))]
        self.dispatcher.on_frame(
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.EMBEDDING_RESPONSE,
                job_id=env.job_id,
                request_id=env.request_id,
                session_id=env.session_id,
                payload={
                    "model": env.payload.get("model", ""),
                    "embeddings": vecs,
                    "prompt_tokens": len(inputs) * 4,
                    "total_tokens": len(inputs) * 4,
                },
            )
        )


def make_test_worker(
    session_id: str,
    runtime_id: str,
    node_name: str = "node-gpu",
    models: Optional[List[str]] = None,
    active_jobs: int = 0,
    max_concurrency: int = 8,
    connected_at: Optional[float] = None,
    ws: Optional[AutoRespondingMockWebSocket] = None,
) -> WorkerSession:
    """Constructs a WorkerSession registered with mock WebSocket."""
    supported = models or ["llama3:latest"]
    now = time.time()
    return WorkerSession(
        session_id=session_id,
        runtime_id=runtime_id,
        runtime_name=node_name,
        websocket=ws or AutoRespondingMockWebSocket(),
        hardware=HardwareSpecs(gpu_name="RTX 4090", vram_total_mb=24576),
        models=[
            ModelInfo(id=m, name=m, status="ready", max_concurrency=max_concurrency)
            for m in supported
        ],
        supported_models=supported,
        connected_at=connected_at if connected_at is not None else now,
        last_heartbeat=now,
        active_jobs=active_jobs,
        max_concurrency=max_concurrency,
        state=SessionState.ACTIVE,
    )


class MockDisconnectRequest:
    """Mock Request for client disconnect detection tests."""

    def __init__(self, is_disconnected_sequence: List[bool]) -> None:
        self._seq = list(is_disconnected_sequence)

    async def is_disconnected(self) -> bool:
        if self._seq:
            return self._seq.pop(0)
        return True


# =============================================================================
# Test Suite 1: High-Frequency Concurrent Chat Completions
# =============================================================================


@pytest.mark.asyncio
class TestConcurrentChatCompletions:
    """Stress tests concurrent chat completion traffic across streaming and non-streaming."""

    async def test_high_frequency_concurrent_streaming_completions(self):
        """
        Verify that 10 concurrent streaming requests are properly load-balanced
        across workers, stream all chunks, terminate with [DONE], and leave zero leaks.
        """
        app = create_app(ServerConfig(job_timeout=10.0))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=10.0)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        # 2 workers: node-1 (capacity 8), node-2 (capacity 8)
        ws1 = AutoRespondingMockWebSocket(dispatcher=dispatcher, delay_per_chunk=0.005)
        ws2 = AutoRespondingMockWebSocket(dispatcher=dispatcher, delay_per_chunk=0.005)
        w1 = make_test_worker(
            "sess_w1", "rt_1", "node-1", models=["llama3:latest"], ws=ws1, max_concurrency=8
        )
        w2 = make_test_worker(
            "sess_w2", "rt_2", "node-2", models=["llama3:latest"], ws=ws2, max_concurrency=8
        )
        await registry.register_session(w1)
        await registry.register_session(w2)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            async def run_stream(idx: int) -> List[str]:
                payload = {
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": f"Prompt {idx}"}],
                    "stream": True,
                }
                async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
                    assert response.status_code == 200
                    assert response.headers["Content-Type"].startswith("text/event-stream")
                    lines = []
                    async for line in response.aiter_lines():
                        if line.strip():
                            lines.append(line)
                    return lines

            # 10 concurrent streaming requests
            results = await asyncio.gather(*(run_stream(i) for i in range(10)))

        assert len(results) == 10
        for stream_lines in results:
            # Check terminal marker
            assert stream_lines[-1] == "data: [DONE]"
            # Check chunks
            for line in stream_lines[:-1]:
                assert line.startswith("data: ")
                chunk_data = json.loads(line[6:])
                assert chunk_data["object"] == "chat.completion.chunk"
                assert "choices" in chunk_data

        # Verify load distribution across workers
        assert w1.active_jobs == 0
        assert w2.active_jobs == 0
        assert len(dispatcher._active_jobs) == 0
        assert len(ws1.sent_envelopes) + len(ws2.sent_envelopes) == 10

    async def test_high_frequency_concurrent_non_streaming_completions(self):
        """
        Verify that 10 concurrent non-streaming requests aggregate full text
        and usage tokens accurately without cross-contamination.
        """
        app = create_app(ServerConfig(job_timeout=10.0))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=10.0)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(
            dispatcher=dispatcher,
            chunks_to_send=["Alpha ", "Beta ", "Gamma"],
            delay_per_chunk=0.005,
        )
        worker = make_test_worker(
            "sess_nonstream", "rt_nonstream", models=["llama3:latest"], ws=ws, max_concurrency=12
        )
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            async def run_req(idx: int) -> Dict[str, Any]:
                payload = {
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": f"Request {idx}"}],
                    "stream": False,
                }
                res = await client.post("/v1/chat/completions", json=payload)
                assert res.status_code == 200
                return res.json()

            results = await asyncio.gather(*(run_req(i) for i in range(10)))

        assert len(results) == 10
        for data in results:
            assert data["object"] == "chat.completion"
            assert data["choices"][0]["message"]["content"] == "Alpha Beta Gamma"
            assert data["usage"]["total_tokens"] == 13

        assert worker.active_jobs == 0
        assert len(dispatcher._active_jobs) == 0

    async def test_concurrent_load_exceeding_capacity_rejection(self):
        """
        Capacity Enforcement: When active jobs hit max_concurrency, additional requests
        must immediately receive HTTP 503 with standard OpenAI error envelope.
        """
        app = create_app(ServerConfig(job_timeout=10.0))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=10.0)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        # Worker with max_concurrency = 2, slow chunk delivery
        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher, delay_per_chunk=0.2)
        worker = make_test_worker(
            "sess_cap", "rt_cap", models=["llama3:latest"], ws=ws, max_concurrency=2
        )
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Send 5 requests at once: first 2 should succeed, remaining 3 should get 503
            async def send_req(i: int):
                return await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "llama3:latest",
                        "messages": [{"role": "user", "content": f"hi {i}"}],
                        "stream": False,
                    },
                )

            responses = await asyncio.gather(*(send_req(i) for i in range(5)))

        status_codes = [r.status_code for r in responses]
        assert 503 in status_codes
        # Inspect 503 response envelope
        err_503 = next(r for r in responses if r.status_code == 503).json()
        assert "error" in err_503
        assert "maximum capacity" in err_503["error"]["message"]
        assert err_503["error"]["type"] == "service_unavailable"
        assert err_503["error"]["code"] == 503

    async def test_max_tokens_parameter_preservation(self):
        """
        Adversarial Parameter Test: Verify that passing standard OpenAI 'max_tokens'
        is correctly mapped and transmitted to the edge worker, rather than dropped
        due to Pydantic alias misconfiguration.
        """
        app = create_app(ServerConfig(job_timeout=5.0))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher, delay_per_chunk=0.005)
        worker = make_test_worker("sess_alias", "rt_alias", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Send request with max_tokens: 123
            await client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": "test max_tokens"}],
                    "max_tokens": 123,
                    "stream": False,
                },
            )

        assert len(ws.sent_envelopes) >= 1
        job_env = ws.sent_envelopes[0]
        # Invariant: edge worker must receive max_tokens = 123
        assert job_env.payload.get("max_tokens") == 123, (
            f"Expected max_tokens=123 to be preserved, got {job_env.payload.get('max_tokens')} "
            "(Indicates Pydantic alias 'max_completion_tokens' drops 'max_tokens' without populate_by_name)"
        )


# =============================================================================
# Test Suite 2: Server-Sent Events (SSE) Stream Verification
# =============================================================================


@pytest.mark.asyncio
class TestSSEStreamVerification:
    """Validates SSE protocol compliance, chunk syntax, terminal markers, and headers."""

    async def test_sse_chunk_syntax_and_done_sentinel(self):
        """
        SSE Invariants:
        1. Every data frame must conform to 'data: {json}\\n\\n'
        2. Terminal event must be exactly 'data: [DONE]\\n\\n'
        3. Object type must be 'chat.completion.chunk'
        """
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(
            dispatcher=dispatcher,
            chunks_to_send=["The", " quick", " brown", " fox"],
            delay_per_chunk=0.005,
        )
        worker = make_test_worker("sess_sse1", "rt_sse1", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                raw_text = await response.aread()
                raw_str = raw_text.decode("utf-8")

        # Split into SSE blocks separated by \n\n
        blocks = [b for b in raw_str.split("\n\n") if b]
        assert len(blocks) >= 5  # 4 token chunks + 1 final empty chunk + 1 [DONE]

        # Check all non-terminal blocks
        for block in blocks[:-1]:
            assert block.startswith("data: ")
            json_part = block[6:]
            payload = json.loads(json_part)
            assert payload["object"] == "chat.completion.chunk"
            assert payload["model"] == "llama3:latest"
            assert isinstance(payload["created"], int)
            assert len(payload["choices"]) == 1
            choice = payload["choices"][0]
            assert choice["index"] == 0
            assert "delta" in choice

        # Terminal block
        assert blocks[-1] == "data: [DONE]"

    async def test_sse_response_headers(self):
        """
        SSE Header Invariants:
        - Content-Type: text/event-stream; charset=utf-8
        - Cache-Control: no-cache
        - X-Accel-Buffering: no
        - Connection: keep-alive
        """
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher, delay_per_chunk=0.005)
        worker = make_test_worker("sess_sse_hdr", "rt_sse_hdr", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                headers = response.headers
                assert headers["Content-Type"].startswith("text/event-stream")
                assert headers["Cache-Control"] == "no-cache"
                assert headers["X-Accel-Buffering"] == "no"
                assert headers["Connection"] == "keep-alive"

    async def test_sse_error_frame_format(self):
        """
        When worker emits JOB_ERROR mid-stream:
        Yields an OpenAI error payload formatted as SSE data, followed by data: [DONE].
        """
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(
            dispatcher=dispatcher,
            job_error_to_send={"error_message": "VRAM OOM exception", "error_code": "cuda_oom"},
            delay_per_chunk=0.005,
        )
        worker = make_test_worker("sess_sse_err", "rt_sse_err", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                raw_text = (await response.aread()).decode("utf-8")

        blocks = [b for b in raw_text.split("\n\n") if b]
        assert len(blocks) == 2
        err_block = json.loads(blocks[0][6:])
        assert "error" in err_block
        assert err_block["error"]["message"] == "VRAM OOM exception"
        assert err_block["error"]["code"] == "cuda_oom"
        assert blocks[1] == "data: [DONE]"


# =============================================================================
# Test Suite 3: Client Disconnect & Cancellation Propagation
# =============================================================================


@pytest.mark.asyncio
class TestClientDisconnectAndCancellation:
    """Stress tests client abort detection, CANCEL_JOB propagation, and resource cleanup."""

    async def test_client_disconnect_polling_detection(self):
        """
        Feature 22: When client_request.is_disconnected() reports True, sse_stream_generator
        must detect the disconnect, dispatch CANCEL_JOB to the worker, and clean up the job.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher, delay_per_chunk=0.05)
        worker = make_test_worker("sess_disc_poll", "rt_disc_poll", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        job_ctx = JobContext(
            job_id="job_disc_poll_1",
            request_id="req_disc_poll_1",
            session_id=worker.session_id,
            model="llama3:latest",
            stream=True,
        )
        dispatcher._active_jobs[job_ctx.job_id] = job_ctx
        registry.mark_job_started(worker.session_id, job_ctx.job_id)

        # Mock request reports disconnected on 2nd poll
        mock_req = MockDisconnectRequest([False, True])

        # Enqueue one token chunk
        await job_ctx.queue.put(
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id=job_ctx.job_id,
                request_id=job_ctx.request_id,
                payload={"delta": "Hello"},
            )
        )

        gen = sse_stream_generator(job_ctx, dispatcher, client_request=mock_req, timeout=5.0)

        # First chunk is consumed
        chunk = await gen.__anext__()
        assert "Hello" in chunk

        # Second poll detects disconnect and halts
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()

        # Invariant: CANCEL_JOB was dispatched to worker
        assert "job_disc_poll_1" in ws.cancelled_jobs
        assert worker.active_jobs == 0
        assert "job_disc_poll_1" not in dispatcher._active_jobs

    async def test_generator_exit_on_stream_close_cancellation(self):
        """
        Adversarial Cancellation Test: When an SSE consumer aborts reading by closing
        the generator (GeneratorExit / aclose()), the streaming engine must propagate
        CANCEL_JOB to the edge worker to halt GPU execution.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher, delay_per_chunk=0.05)
        worker = make_test_worker("sess_gexit", "rt_gexit", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        job_ctx = JobContext(
            job_id="job_gexit_1",
            request_id="req_gexit_1",
            session_id=worker.session_id,
            model="llama3:latest",
            stream=True,
        )
        dispatcher._active_jobs[job_ctx.job_id] = job_ctx
        registry.mark_job_started(worker.session_id, job_ctx.job_id)

        await job_ctx.queue.put(
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id=job_ctx.job_id,
                request_id=job_ctx.request_id,
                payload={"delta": "Initial"},
            )
        )

        gen = sse_stream_generator(job_ctx, dispatcher, client_request=None, timeout=5.0)
        chunk = await gen.__anext__()
        assert "Initial" in chunk

        # Client disconnects and closes the generator (raises GeneratorExit)
        await gen.aclose()

        # Invariant: CANCEL_JOB must be transmitted to worker on client abort
        assert "job_gexit_1" in ws.cancelled_jobs, (
            "Expected CANCEL_JOB to be sent on generator close (GeneratorExit), but it was not. "
            "(Indicates sse_stream_generator catches asyncio.CancelledError but misses GeneratorExit)"
        )

    async def test_non_streaming_client_abort_cancellation(self):
        """
        Verify that cancelling a non-streaming request triggers CANCEL_JOB to the worker.
        """
        app = create_app(ServerConfig(job_timeout=5.0))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(
            dispatcher=dispatcher,
            chunks_to_send=["Slow1", "Slow2"],
            delay_per_chunk=0.5,
        )
        worker = make_test_worker("sess_nonstream_cancel", "rt_nc", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            req_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "llama3:latest",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                    },
                )
            )
            await asyncio.sleep(0.05)
            req_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await req_task

        await asyncio.sleep(0.05)
        # Verify CANCEL_JOB was dispatched
        assert len(ws.cancelled_jobs) >= 1
        assert worker.active_jobs == 0
        assert len(dispatcher._active_jobs) == 0


# =============================================================================
# Test Suite 4: Embeddings Endpoint Stress
# =============================================================================


@pytest.mark.asyncio
class TestEmbeddingsEndpointStress:
    """Stress tests POST /v1/embeddings input formats, 2D float arrays, and error handling."""

    async def test_single_string_input_embedding(self):
        """Verify embeddings with single string input ('input': 'text')."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher)
        worker = make_test_worker("sess_emb1", "rt_emb1", models=["nomic-embed-text"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/embeddings",
                json={"model": "nomic-embed-text", "input": "The quick brown fox"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["object"] == "list"
            assert len(data["data"]) == 1
            item = data["data"][0]
            assert item["object"] == "embedding"
            assert item["index"] == 0
            assert isinstance(item["embedding"], list)
            assert all(isinstance(x, float) for x in item["embedding"])
            assert data["usage"]["total_tokens"] > 0

    async def test_multi_string_array_input_embedding(self):
        """Verify embeddings with batch input array ('input': ['a', 'b', 'c'])."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher)
        worker = make_test_worker("sess_emb2", "rt_emb2", models=["nomic-embed-text"], ws=ws)
        await registry.register_session(worker)

        inputs = ["apple", "banana", "cherry"]
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/embeddings",
                json={"model": "nomic-embed-text", "input": inputs},
            )
            assert res.status_code == 200
            data = res.json()
            assert len(data["data"]) == 3
            for idx, item in enumerate(data["data"]):
                assert item["index"] == idx
                assert len(item["embedding"]) == 3

    async def test_empty_input_array_rejected_400(self):
        """Verify empty input array is rejected with HTTP 400 Bad Request."""
        app = create_app(ServerConfig())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/embeddings", json={"model": "nomic-embed-text", "input": []}
            )
            assert res.status_code == 400
            err = res.json()["error"]
            assert err["param"] == "input"
            assert err["code"] == "invalid_input"

    async def test_invalid_input_types_rejected(self):
        """Verify invalid input types (non-strings) are rejected with standard OpenAI envelope."""
        app = create_app(ServerConfig())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/embeddings", json={"model": "nomic-embed-text", "input": ["valid", 12345]}
            )
            assert res.status_code in (400, 422)
            err = res.json()["error"]
            assert "input" in str(err.get("param", ""))

    async def test_missing_model_rejected_400(self):
        """Verify empty model string is rejected with HTTP 400 Bad Request."""
        app = create_app(ServerConfig())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post("/v1/embeddings", json={"model": "   ", "input": "text"})
            assert res.status_code == 400
            err = res.json()["error"]
            assert err["param"] == "model"
            assert err["code"] == "missing_model"

    async def test_embedding_worker_job_error_propagation(self):
        """
        Adversarial Error Propagation Test: When an edge worker returns JOB_ERROR
        for an embedding request, the gateway must return HTTP 502 Bad Gateway
        rather than masking it as HTTP 500 Internal Server Error.
        """
        app = create_app(ServerConfig(job_timeout=5.0))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(
            dispatcher=dispatcher,
            job_error_to_send={
                "error_message": "Embedding model failure",
                "error_code": "model_fault",
            },
        )
        worker = make_test_worker("sess_emb_err", "rt_emb_err", models=["nomic-embed-text"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/embeddings",
                json={"model": "nomic-embed-text", "input": "text to embed"},
            )
            # Invariant: worker error during execution must result in HTTP 502 Bad Gateway
            assert res.status_code == 502, (
                f"Expected HTTP 502 for worker JOB_ERROR, got HTTP {res.status_code}: {res.text} "
                "(Indicates embeddings route caught generic Exception instead of forwarding HTTPException)"
            )

    async def test_embedding_timeout_propagation(self):
        """
        Adversarial Timeout Test: When an embedding request times out, the gateway
        must return HTTP 504 Gateway Timeout rather than masking it as HTTP 500.
        """
        app = create_app(ServerConfig(job_timeout=0.2))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=0.2)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        # Worker simulates timeout by not responding
        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher, simulate_timeout=True)
        worker = make_test_worker("sess_emb_to", "rt_emb_to", models=["nomic-embed-text"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/embeddings",
                json={"model": "nomic-embed-text", "input": "text to embed"},
            )
            # Invariant: timeout must result in HTTP 504 Gateway Timeout
            assert res.status_code == 504, (
                f"Expected HTTP 504 for embedding timeout, got HTTP {res.status_code}: {res.text} "
                "(Indicates embeddings route caught generic Exception instead of forwarding HTTPException)"
            )


# =============================================================================
# Test Suite 5: Models Endpoint Stress & Tag Normalization
# =============================================================================


@pytest.mark.asyncio
class TestModelsEndpointStress:
    """Stress tests GET /v1/models and GET /v1/models/{model:path} with tag normalization."""

    async def test_list_models_empty_and_populated(self):
        """Verify GET /v1/models behavior on empty registry and populated mesh."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        app.state.registry = registry

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Empty registry
            res_empty = await client.get("/v1/models")
            assert res_empty.status_code == 200
            assert res_empty.json() == {"object": "list", "data": []}

            # 2. Add workers with overlapping and distinct models
            w1 = make_test_worker("s_m1", "rt_m1", models=["llama3:latest", "mistral:7b"])
            w2 = make_test_worker("s_m2", "rt_m2", models=["llama3:latest", "qwen2.5:0.5b"])
            await registry.register_session(w1)
            await registry.register_session(w2)

            res_pop = await client.get("/v1/models")
            assert res_pop.status_code == 200
            data = res_pop.json()["data"]
            model_ids = [m["id"] for m in data]
            assert model_ids == ["llama3:latest", "mistral:7b", "qwen2.5:0.5b"]

    async def test_retrieve_model_tag_normalization(self):
        """
        Verify tag normalization:
        - 'llama3' resolves to worker providing 'llama3:latest'
        - 'mistral:latest' resolves to worker providing 'mistral'
        """
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        app.state.registry = registry

        w = make_test_worker("s_norm", "rt_norm", models=["llama3:latest", "mistral"])
        await registry.register_session(w)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. llama3 -> llama3:latest
            r1 = await client.get("/v1/models/llama3")
            assert r1.status_code == 200
            assert r1.json()["id"] == "llama3:latest"

            # 2. llama3:latest -> llama3:latest
            r2 = await client.get("/v1/models/llama3:latest")
            assert r2.status_code == 200
            assert r2.json()["id"] == "llama3:latest"

            # 3. mistral:latest -> mistral
            r3 = await client.get("/v1/models/mistral:latest")
            assert r3.status_code == 200
            assert r3.json()["id"] == "mistral"

    async def test_retrieve_model_with_slashes_in_path(self):
        """Verify models with slashes in name (e.g. org/model) are captured by {model:path}."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        app.state.registry = registry

        w = make_test_worker("s_slash", "rt_slash", models=["meta-llama/Meta-Llama-3-8B-Instruct"])
        await registry.register_session(w)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get("/v1/models/meta-llama/Meta-Llama-3-8B-Instruct")
            assert res.status_code == 200
            assert res.json()["id"] == "meta-llama/Meta-Llama-3-8B-Instruct"

    async def test_retrieve_nonexistent_model_returns_404(self):
        """Verify nonexistent model returns HTTP 404 with OpenAI error envelope."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        app.state.registry = registry

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get("/v1/models/nonexistent-model")
            assert res.status_code == 404
            err = res.json()["error"]
            assert "does not exist" in err["message"]
            assert err["type"] == "invalid_request_error"
            assert err["param"] == "model"
            assert err["code"] == "model_not_found"


# =============================================================================
# Test Suite 6: OpenAI Error Envelopes Across Status Codes
# =============================================================================


@pytest.mark.asyncio
class TestOpenAIErrorEnvelopesAcrossStatuses:
    """
    Verifies that error responses across all required status codes return
    the strict OpenAI schema: {"error": {"message": ..., "type": ..., "param": ..., "code": ...}}
    """

    def _assert_valid_envelope(
        self, data: Dict[str, Any], expected_type: Optional[str] = None
    ) -> None:
        assert "error" in data, f"Missing 'error' root key in {data}"
        err = data["error"]
        assert "message" in err and isinstance(err["message"], str) and len(err["message"]) > 0
        assert "type" in err and isinstance(err["type"], str) and len(err["type"]) > 0
        assert "param" in err  # May be None or str
        assert "code" in err and err["code"] is not None
        if expected_type:
            assert err["type"] == expected_type

    async def test_error_envelope_400_bad_request(self):
        """Status 400 Bad Request error envelope."""
        app = create_app(ServerConfig())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post("/v1/embeddings", json={"model": "test", "input": []})
            assert res.status_code == 400
            self._assert_valid_envelope(res.json(), expected_type="invalid_request_error")

    async def test_error_envelope_401_unauthorized(self):
        """Status 401 Unauthorized error envelope when master API key is required."""
        app = create_app(ServerConfig(master_api_key=SecretStr("vnt_secret_123")))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Without token
            res = await client.get("/v1/models")
            assert res.status_code == 401
            self._assert_valid_envelope(res.json(), expected_type="invalid_request_error")
            assert res.json()["error"]["code"] == "invalid_api_key"

            # With incorrect token
            res_bad = await client.get("/v1/models", headers={"Authorization": "Bearer bad_token"})
            assert res_bad.status_code == 401
            self._assert_valid_envelope(res_bad.json(), expected_type="invalid_request_error")

    async def test_error_envelope_404_not_found(self):
        """Status 404 Not Found error envelope on model and route not found."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        app.state.registry = registry

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1. Model not found
            res_model = await client.get("/v1/models/missing-model")
            assert res_model.status_code == 404
            self._assert_valid_envelope(res_model.json(), expected_type="invalid_request_error")

            # 2. Path not found
            res_route = await client.get("/v1/unknown-endpoint")
            assert res_route.status_code == 404
            self._assert_valid_envelope(res_route.json(), expected_type="invalid_request_error")
            assert res_route.json()["error"]["code"] == "not_found"

    async def test_error_envelope_405_method_not_allowed(self):
        """Status 405 Method Not Allowed error envelope."""
        app = create_app(ServerConfig())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post("/v1/models")
            assert res.status_code == 405
            self._assert_valid_envelope(res.json())
            assert res.json()["error"]["code"] == "method_not_allowed"

    async def test_error_envelope_422_unprocessable_entity(self):
        """Status 422 Unprocessable Entity error envelope on Pydantic validation failure."""
        app = create_app(ServerConfig())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Empty JSON payload missing required 'model' and 'messages'
            res = await client.post("/v1/chat/completions", json={})
            assert res.status_code == 422
            self._assert_valid_envelope(res.json(), expected_type="invalid_request_error")
            assert res.json()["error"]["code"] == "validation_error"

    async def test_error_envelope_502_bad_gateway(self):
        """Status 502 Bad Gateway error envelope on worker JOB_ERROR."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        ws = AutoRespondingMockWebSocket(
            dispatcher=dispatcher,
            job_error_to_send={"error_message": "CUDA kernel failure", "error_code": "cuda_err"},
            delay_per_chunk=0.005,
        )
        worker = make_test_worker("sess_502", "rt_502", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
            assert res.status_code == 502
            self._assert_valid_envelope(res.json(), expected_type="server_error")
            assert res.json()["error"]["message"] == "CUDA kernel failure"

    async def test_error_envelope_503_service_unavailable(self):
        """Status 503 Service Unavailable error envelope when no worker provides model."""
        app = create_app(ServerConfig())
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "nonexistent-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
            assert res.status_code == 503
            self._assert_valid_envelope(res.json(), expected_type="service_unavailable")
            assert res.json()["error"]["code"] == 503

    async def test_error_envelope_504_gateway_timeout(self):
        """Status 504 Gateway Timeout error envelope when worker fails to respond within deadline."""
        app = create_app(ServerConfig(job_timeout=0.2))
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=0.2)
        app.state.registry = registry
        app.state.dispatcher = dispatcher

        # Worker that accepts envelope but never responds
        ws = AutoRespondingMockWebSocket(dispatcher=dispatcher, simulate_timeout=True)
        worker = make_test_worker("sess_504", "rt_504", models=["llama3:latest"], ws=ws)
        await registry.register_session(worker)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama3:latest",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
            assert res.status_code == 504
            self._assert_valid_envelope(res.json(), expected_type="timeout")
            assert res.json()["error"]["code"] == 504
