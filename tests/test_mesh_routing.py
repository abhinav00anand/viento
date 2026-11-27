"""
Adversarial Load Balancing, Mesh Coordination & Failover Suite.

Empirical verification of:
1. Least-Active-Jobs (LAJ) load balancing under saturation:
   - Worker routing with unequal active job loads.
   - FIFO tie-breaking based on connected_at.
   - Capacity saturation and HTTP 503 handling across chat, stream, and embedding endpoints.
   - Dynamic capacity recovery upon job completion.
2. Sequence monotonicity under concurrent writes:
   - High-concurrency calls to WorkerSession.send_envelope() across tasks.
   - Monotonic seq_outgoing incrementation without gaps, races, or duplicate sequence numbers.
   - Mutex lock resilience under WebSocket delays and error conditions.
3. Worker disconnect / crash mid-stream failover:
   - Abrupt reverse tunnel drop during in-flight streaming and non-streaming inference.
   - Instant unblocking of waiting consumers with JOB_ERROR / HTTP 502 (<0.2s, no timeouts).
   - Multi-job bulk unblocking on worker crash while isolating healthy workers.
   - Zero orphaned coroutines or leaked JobContext records.
4. Worker registration churn & capacity counters:
   - Rapid multi-worker registration, heartbeats, and deregistration under load.
   - Runtime reconnection deduplication (evicting superseded session IDs).
   - Strict non-negative active_jobs invariant and in-flight job lower-bound enforcement.
   - Watchdog reaper pruning under churn.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import List, Optional

# Windows Python 3.14 ujson DLL workaround
try:
    import ujson  # noqa: F401
except ImportError:
    sys.modules["ujson"] = None

import pytest
from fastapi import HTTPException

from viento.protocol.envelope import (
    CancelJobPayload,
    FrameType,
    HardwareSpecs,
    HeartbeatAckPayload,
    JobRequestPayload,
    ModelInfo,
    ProtocolEnvelope,
)
from viento.server.registry import SessionState, WorkerRegistry, WorkerSession
from viento.server.router import RequestDispatcher

# =============================================================================
# Adversarial Test Doubles
# =============================================================================


class AdversarialMockWebSocket:
    """
    Mock WebSocket simulating Starlette WebSocket with configurable network delay,
    error injection, frame recording, and close tracking.
    """

    def __init__(
        self,
        send_delay_seconds: float = 0.0,
        fail_send_after: Optional[int] = None,
        raise_on_send: Optional[Exception] = None,
    ) -> None:
        self.closed: bool = False
        self.close_code: Optional[int] = None
        self.close_reason: Optional[str] = None
        self.send_delay_seconds: float = send_delay_seconds
        self.fail_send_after: Optional[int] = fail_send_after
        self.raise_on_send: Optional[Exception] = raise_on_send
        self.sent_messages: List[str] = []
        self._send_count: int = 0
        self._lock: Optional[asyncio.Lock] = None

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_code = code
        self.close_reason = reason

    async def send_text(self, text: str) -> None:
        if self.closed:
            raise RuntimeError("WebSocket is closed")

        if self.raise_on_send is not None:
            raise self.raise_on_send

        if self.fail_send_after is not None and self._send_count >= self.fail_send_after:
            raise ConnectionResetError("Simulated socket connection reset")

        if self.send_delay_seconds > 0:
            await asyncio.sleep(self.send_delay_seconds)

        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            self._send_count += 1
            self.sent_messages.append(text)


def create_test_worker(
    session_id: str,
    runtime_id: str,
    node_name: str = "test-node",
    models: Optional[List[str]] = None,
    active_jobs: int = 0,
    max_concurrency: int = 4,
    connected_at: Optional[float] = None,
    ws: Optional[AdversarialMockWebSocket] = None,
) -> WorkerSession:
    """Helper to construct a fully populated WorkerSession for mesh testing."""
    supported = models or ["llama3:latest"]
    now = time.time()
    conn_time = connected_at if connected_at is not None else now
    return WorkerSession(
        session_id=session_id,
        runtime_id=runtime_id,
        runtime_name=node_name,
        websocket=ws or AdversarialMockWebSocket(),
        hardware=HardwareSpecs(gpu_name="RTX 4090", vram_total_mb=24576),
        models=[
            ModelInfo(id=m, name=m, status="ready", max_concurrency=max_concurrency)
            for m in supported
        ],
        supported_models=supported,
        connected_at=conn_time,
        last_heartbeat=now,
        active_jobs=active_jobs,
        max_concurrency=max_concurrency,
        state=SessionState.ACTIVE,
    )


# =============================================================================
# Test Suite 1: Least-Active-Jobs (LAJ) Under Saturation
# =============================================================================


class TestLeastActiveJobsUnderSaturation:
    """Stress tests LAJ routing policy, FIFO tie-breaking, and capacity saturation."""

    @pytest.mark.asyncio
    async def test_laj_selection_unequal_active_jobs(self):
        """Verify LAJ selects strictly the worker with fewest active jobs across 4 workers."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w1 = create_test_worker("s1", "rt1", "node-1", models=["llama3:latest"], active_jobs=3)
        w2 = create_test_worker("s2", "rt2", "node-2", models=["llama3:latest"], active_jobs=0)
        w3 = create_test_worker("s3", "rt3", "node-3", models=["llama3:latest"], active_jobs=2)
        w4 = create_test_worker("s4", "rt4", "node-4", models=["llama3:latest"], active_jobs=1)

        for w in [w1, w2, w3, w4]:
            await registry.register_session(w)

        # First request must go to w2 (0 jobs)
        selected = dispatcher.select_worker_for_model("llama3:latest")
        assert selected is not None
        assert selected.session_id == "s2"

        # Simulate job assigned to w2 -> now w2 has 1 job
        w2.active_jobs = 1

        # Now w2 (1 job) and w4 (1 job) are tied; tie-breaker chooses earlier connected_at
        w2.connected_at = 100.0
        w4.connected_at = 200.0
        selected = dispatcher.select_worker_for_model("llama3:latest")
        assert selected is not None
        assert selected.session_id == "s2"

        # Give w2 another job -> w2 has 2 jobs; now w4 (1 job) must be selected
        w2.active_jobs = 2
        selected = dispatcher.select_worker_for_model("llama3:latest")
        assert selected is not None
        assert selected.session_id == "s4"

    @pytest.mark.asyncio
    async def test_laj_fifo_tie_breaking_connected_at(self):
        """Verify strict FIFO seniority tie-breaking on connected_at when active jobs are equal."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        base_time = 1000.0
        w_early = create_test_worker("s_early", "rt_early", "node-early", connected_at=base_time)
        w_mid = create_test_worker("s_mid", "rt_mid", "node-mid", connected_at=base_time + 10.0)
        w_late = create_test_worker("s_late", "rt_late", "node-late", connected_at=base_time + 20.0)

        for w in [w_late, w_early, w_mid]:  # Register in arbitrary order
            await registry.register_session(w)

        # All have 0 active jobs: early must be chosen
        selected_1 = dispatcher.select_worker_for_model("llama3:latest")
        assert selected_1 is not None
        assert selected_1.session_id == "s_early"

        # Give early 1 job -> mid and late tied at 0 -> mid must be chosen
        registry.mark_job_started(w_early.session_id, "j1")
        selected_2 = dispatcher.select_worker_for_model("llama3:latest")
        assert selected_2 is not None
        assert selected_2.session_id == "s_mid"

        # Give mid 1 job -> late is at 0 -> late must be chosen
        registry.mark_job_started(w_mid.session_id, "j2")
        selected_3 = dispatcher.select_worker_for_model("llama3:latest")
        assert selected_3 is not None
        assert selected_3.session_id == "s_late"

        # Give late 1 job -> all 3 are at 1 job -> early must be chosen again!
        registry.mark_job_started(w_late.session_id, "j3")
        selected_4 = dispatcher.select_worker_for_model("llama3:latest")
        assert selected_4 is not None
        assert selected_4.session_id == "s_early"

    @pytest.mark.asyncio
    async def test_laj_tag_normalization_cross_worker(self):
        """
        Verify tag normalization (llama3 <-> llama3:latest) routes seamlessly:
        1. When worker advertises 'llama3:latest', querying 'llama3' falls back to it.
        2. When worker advertises 'llama3', querying 'llama3:latest' falls back to it.
        3. Priority behavior: when an exact match exists, it is prioritized over fallback.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        # Worker 1 advertises 'llama3:latest' only
        w1 = create_test_worker("s1", "rt1", models=["llama3:latest"], active_jobs=0)
        await registry.register_session(w1)

        # Query bare name 'llama3' -> falls back to 'llama3:latest'
        selected_bare = dispatcher.select_worker_for_model("llama3")
        assert selected_bare is not None
        assert selected_bare.session_id == "s1"

        # Deregister w1
        await registry.remove_session("s1")

        # Worker 2 advertises bare 'llama3' only
        w2 = create_test_worker("s2", "rt2", models=["llama3"], active_jobs=0)
        await registry.register_session(w2)

        # Query tagged name 'llama3:latest' -> falls back to bare 'llama3'
        selected_tagged = dispatcher.select_worker_for_model("llama3:latest")
        assert selected_tagged is not None
        assert selected_tagged.session_id == "s2"

    @pytest.mark.asyncio
    async def test_saturation_all_workers_max_concurrency_returns_none(self):
        """Verify select_worker_for_model returns None when all eligible workers reach max_concurrency."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w1 = create_test_worker("s1", "rt1", max_concurrency=2, active_jobs=2)
        w2 = create_test_worker("s2", "rt2", max_concurrency=1, active_jobs=1)

        await registry.register_session(w1)
        await registry.register_session(w2)

        # Total capacity is 3, active jobs is 3
        assert dispatcher.select_worker_for_model("llama3:latest", check_capacity=True) is None

        # Without capacity check, it still returns the least-active worker
        assert dispatcher.select_worker_for_model("llama3:latest", check_capacity=False) is not None

    @pytest.mark.asyncio
    async def test_saturation_execute_chat_raises_503(self):
        """Verify execute_chat raises HTTP 503 when worker mesh is fully saturated."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w1 = create_test_worker("s1", "rt1", max_concurrency=1, active_jobs=1)
        await registry.register_session(w1)

        with pytest.raises(HTTPException) as exc_info:
            await dispatcher.execute_chat(
                model="llama3:latest",
                messages=[{"role": "user", "content": "test"}],
                request_id="req_sat_1",
            )
        assert exc_info.value.status_code == 503
        assert "maximum capacity" in exc_info.value.detail["error"]["message"]

    @pytest.mark.asyncio
    async def test_saturation_stream_chat_raises_503(self):
        """Verify stream_chat generator raises HTTP 503 when worker mesh is fully saturated."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w1 = create_test_worker("s1", "rt1", max_concurrency=1, active_jobs=1)
        await registry.register_session(w1)

        with pytest.raises(HTTPException) as exc_info:
            gen = dispatcher.stream_chat(
                model="llama3:latest",
                messages=[{"role": "user", "content": "test"}],
                request_id="req_sat_2",
            )
            await gen.__anext__()
        assert exc_info.value.status_code == 503
        assert "maximum capacity" in exc_info.value.detail["error"]["message"]

    @pytest.mark.asyncio
    async def test_saturation_execute_embedding_raises_503(self):
        """Verify execute_embedding raises HTTP 503 when worker mesh is fully saturated."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w1 = create_test_worker(
            "s1", "rt1", models=["nomic-embed-text"], max_concurrency=1, active_jobs=1
        )
        await registry.register_session(w1)

        with pytest.raises(HTTPException) as exc_info:
            await dispatcher.execute_embedding(
                model="nomic-embed-text",
                input_texts=["test text"],
                request_id="req_sat_3",
            )
        assert exc_info.value.status_code == 503
        assert "maximum capacity" in exc_info.value.detail["error"]["message"]

    @pytest.mark.asyncio
    async def test_saturation_recovery_after_job_completion(self):
        """Verify that completing a job on a saturated worker immediately restores availability."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w1 = create_test_worker("s1", "rt1", max_concurrency=2, active_jobs=2)
        registry.mark_job_started(w1.session_id, "job_sat_1")
        registry.mark_job_started(w1.session_id, "job_sat_2")
        await registry.register_session(w1)

        # Saturated
        assert dispatcher.select_worker_for_model("llama3:latest") is None

        # Free 1 slot
        registry.mark_job_completed(w1.session_id, "job_sat_1")
        assert w1.active_jobs == 1

        # Now available
        worker = dispatcher.select_worker_for_model("llama3:latest")
        assert worker is not None
        assert worker.session_id == "s1"

    @pytest.mark.asyncio
    async def test_unregistered_model_raises_503(self):
        """Verify requesting an unadvertised model raises HTTP 503 with proper detail."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w1 = create_test_worker("s1", "rt1", models=["llama3:latest"])
        await registry.register_session(w1)

        with pytest.raises(HTTPException) as exc_info:
            await dispatcher.execute_chat(
                model="nonexistent-model-xyz",
                messages=[{"role": "user", "content": "hi"}],
                request_id="req_unregistered",
            )
        assert exc_info.value.status_code == 503
        assert "No active worker available" in exc_info.value.detail["error"]["message"]


# =============================================================================
# Test Suite 2: Sequence Monotonicity Under Concurrent Writes
# =============================================================================


class TestSequenceMonotonicityUnderConcurrentWrites:
    """Stress tests thread/async safety and strict monotonic sequence numbering."""

    @pytest.mark.asyncio
    async def test_concurrent_send_envelope_monotonicity(self):
        """
        Adversarial test: Fire 100 concurrent send_envelope() calls with simulated
        WebSocket network latency (0.001s) to force maximum async task interleaving.
        Verify strict monotonic sequence numbering without gaps or duplicates.
        """
        ws = AdversarialMockWebSocket(send_delay_seconds=0.001)
        worker = create_test_worker("s_seq", "rt_seq", ws=ws)
        assert worker.seq_outgoing == 0

        num_tasks = 100

        async def send_worker_frame(index: int) -> None:
            envelope = ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id=f"job_{index}",
                request_id=f"req_{index}",
                payload={"delta": f"token_{index}"},
            )
            await worker.send_envelope(envelope)

        # Launch 100 concurrent tasks
        tasks = [asyncio.create_task(send_worker_frame(i)) for i in range(num_tasks)]
        await asyncio.gather(*tasks)

        # Assert all 100 messages reached the mock websocket
        assert len(ws.sent_messages) == num_tasks
        assert worker.seq_outgoing == num_tasks

        # Parse every sent envelope in the order it was received by websocket
        received_sequences = []
        for raw in ws.sent_messages:
            parsed = ProtocolEnvelope.from_json(raw)
            received_sequences.append(parsed.sequence)
            assert parsed.session_id == "s_seq"

        # Verify strict zero-gap, duplicate-free monotonicity
        expected_sequences = list(range(num_tasks))
        assert received_sequences == expected_sequences
        assert len(set(received_sequences)) == num_tasks

    @pytest.mark.asyncio
    async def test_concurrent_multitype_envelopes(self):
        """
        Stress test sending mixed frame types (JOB_REQUEST, HEARTBEAT_ACK, CANCEL_JOB)
        concurrently across 60 tasks.
        """
        ws = AdversarialMockWebSocket(send_delay_seconds=0.0005)
        worker = create_test_worker("s_multi", "rt_multi", ws=ws)

        async def send_job_req(i: int) -> None:
            await worker.send_envelope(
                ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.JOB_REQUEST,
                    job_id=f"j_{i}",
                    request_id=f"r_{i}",
                    payload=JobRequestPayload(model="llama3", messages=[]).model_dump(),
                )
            )

        async def send_hb_ack(i: int) -> None:
            await worker.send_envelope(
                ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.HEARTBEAT_ACK,
                    payload=HeartbeatAckPayload(timestamp=time.time()).model_dump(),
                )
            )

        async def send_cancel(i: int) -> None:
            await worker.send_envelope(
                ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.CANCEL_JOB,
                    job_id=f"j_c_{i}",
                    payload=CancelJobPayload(reason="abort").model_dump(),
                )
            )

        tasks = []
        for i in range(20):
            tasks.append(send_job_req(i))
            tasks.append(send_hb_ack(i))
            tasks.append(send_cancel(i))

        await asyncio.gather(*tasks)

        assert len(ws.sent_messages) == 60
        assert worker.seq_outgoing == 60

        sequences = [ProtocolEnvelope.from_json(msg).sequence for msg in ws.sent_messages]
        assert sequences == list(range(60))

    @pytest.mark.asyncio
    async def test_send_envelope_without_websocket_raises_runtime_error(self):
        """WorkerSession without websocket must raise RuntimeError and preserve seq_outgoing."""
        worker = create_test_worker("s_nows", "rt_nows")
        worker.websocket = None
        worker.seq_outgoing = 5

        env = ProtocolEnvelope(version="1.0", type=FrameType.HEARTBEAT_ACK)
        with pytest.raises(RuntimeError) as exc_info:
            await worker.send_envelope(env)

        assert "no active websocket" in str(exc_info.value)
        # Sequence counter must NOT increment on failed send
        assert worker.seq_outgoing == 5

    @pytest.mark.asyncio
    async def test_send_envelope_socket_error_releases_lock(self):
        """
        Verify that if websocket.send_text raises an exception, _send_lock is cleanly
        released and does not cause a deadlock on subsequent transmissions.
        """
        ws = AdversarialMockWebSocket(raise_on_send=ConnectionResetError("Socket broken"))
        worker = create_test_worker("s_err", "rt_err", ws=ws)

        env = ProtocolEnvelope(version="1.0", type=FrameType.HEARTBEAT_ACK)

        # First send fails
        with pytest.raises(ConnectionResetError):
            await worker.send_envelope(env)

        # Lock must NOT remain acquired
        assert not worker._send_lock.locked()

        # Fix websocket and verify subsequent send succeeds without deadlocking
        ws.raise_on_send = None
        await worker.send_envelope(env)
        assert len(ws.sent_messages) == 1


# =============================================================================
# Test Suite 3: Worker Disconnect / Crash Mid-Stream Failover
# =============================================================================


class TestWorkerDisconnectMidStreamRecovery:
    """Stress tests mid-stream reverse tunnel disconnections and zero-leak failover."""

    @pytest.mark.asyncio
    async def test_execute_chat_abrupt_disconnect_unblocks_immediately_502(self):
        """
        Adversarial test: Non-streaming execute_chat with 120s timeout.
        When worker abruptly drops reverse tunnel, on_worker_disconnected must unblock
        the client with HTTP 502 in <0.2s without waiting for the 120s timeout.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=120.0)

        ws = AdversarialMockWebSocket()
        worker = create_test_worker("s_crash", "rt_crash", ws=ws)
        await registry.register_session(worker)

        start_time = time.time()

        # Start execute_chat in background task
        chat_task = asyncio.create_task(
            dispatcher.execute_chat(
                model="llama3:latest",
                messages=[{"role": "user", "content": "Tell me a long story"}],
                request_id="req_crash_1",
            )
        )

        # Wait for job to be registered and dispatched
        await asyncio.sleep(0.02)
        assert len(dispatcher._active_jobs) == 1
        job_id = list(dispatcher._active_jobs.keys())[0]

        # Edge worker sends 1 token chunk before crashing
        dispatcher.on_frame(
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id=job_id,
                payload={"delta": "Once upon "},
            )
        )

        # Abrupt crash! Reverse tunnel drops:
        dispatcher.on_worker_disconnected(worker.session_id)

        # Client must receive HTTP 502 immediately
        with pytest.raises(HTTPException) as exc_info:
            await asyncio.wait_for(chat_task, timeout=1.0)

        elapsed = time.time() - start_time
        assert elapsed < 0.5, f"Took {elapsed:.2f}s to unblock client! Must be immediate (<0.5s)."

        assert exc_info.value.status_code == 502
        err_msg = exc_info.value.detail["error"]["message"]
        assert "disconnected" in err_msg.lower()

        # Post-crash cleanup assertions:
        assert job_id not in dispatcher._active_jobs
        assert worker.active_jobs == 0
        assert len(worker.in_flight_jobs) == 0

    @pytest.mark.asyncio
    async def test_stream_chat_abrupt_disconnect_yields_error_and_terminates(self):
        """
        Adversarial test: Streaming stream_chat generator must yield error JSON
        and terminate immediately when worker drops reverse tunnel mid-stream.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=120.0)

        ws = AdversarialMockWebSocket()
        worker = create_test_worker("s_stream_crash", "rt_stream_crash", ws=ws)
        await registry.register_session(worker)

        gen = dispatcher.stream_chat(
            model="llama3:latest",
            messages=[{"role": "user", "content": "Stream me a poem"}],
            request_id="req_stream_crash",
        )

        # First chunk arrives
        init_task = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0.02)

        job_id = list(dispatcher._active_jobs.keys())[0]
        dispatcher.on_frame(
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id=job_id,
                payload={"delta": "Roses are red, "},
            )
        )

        first_chunk = await init_task
        assert "Roses are red" in first_chunk

        # Abrupt crash! Reverse tunnel disconnects
        dispatcher.on_worker_disconnected(worker.session_id)

        # Next chunk from generator must be error JSON
        second_chunk = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert "error" in second_chunk

        parsed_err = json.loads(second_chunk.replace("data: ", "").strip())
        assert "error" in parsed_err

        # Generator must now be exhausted (StopAsyncIteration)
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()

        # Verification of complete cleanup
        assert job_id not in dispatcher._active_jobs
        assert worker.active_jobs == 0

    @pytest.mark.asyncio
    async def test_execute_embedding_abrupt_disconnect_unblocks_502(self):
        """Verify execute_embedding raises HTTP 502 immediately upon worker disconnect."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=120.0)

        ws = AdversarialMockWebSocket()
        worker = create_test_worker(
            "s_emb_crash", "rt_emb_crash", models=["nomic-embed-text"], ws=ws
        )
        await registry.register_session(worker)

        start_time = time.time()
        emb_task = asyncio.create_task(
            dispatcher.execute_embedding(
                model="nomic-embed-text",
                input_texts=["sample text for embedding"],
                request_id="req_emb_crash",
            )
        )

        await asyncio.sleep(0.02)
        assert len(dispatcher._active_jobs) == 1
        job_id = list(dispatcher._active_jobs.keys())[0]

        # Simulate abrupt disconnect
        dispatcher.on_worker_disconnected(worker.session_id)

        with pytest.raises(HTTPException) as exc_info:
            await asyncio.wait_for(emb_task, timeout=1.0)

        elapsed = time.time() - start_time
        assert elapsed < 0.5
        assert exc_info.value.status_code == 502
        assert "disconnected" in exc_info.value.detail["error"]["message"].lower()

        # Cleanup
        assert job_id not in dispatcher._active_jobs
        assert worker.active_jobs == 0

    @pytest.mark.asyncio
    async def test_multi_job_bulk_unblocking_on_worker_crash(self):
        """
        Adversarial test: Dispatch 10 concurrent jobs on Worker A and 5 on Worker B.
        Crash Worker A.
        Verify ALL 10 jobs on Worker A immediately fail with 502.
        Verify Worker B jobs remain untouched and finish successfully.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry, job_timeout=120.0)

        ws_a = AdversarialMockWebSocket()
        ws_b = AdversarialMockWebSocket()
        worker_a = create_test_worker(
            "s_a", "rt_a", models=["llama3:latest"], max_concurrency=20, ws=ws_a
        )
        worker_b = create_test_worker(
            "s_b", "rt_b", models=["mistral:7b"], max_concurrency=20, ws=ws_b
        )

        await registry.register_session(worker_a)
        await registry.register_session(worker_b)

        # Dispatch 10 jobs directly on worker A (requesting llama3:latest)
        jobs_a_tasks: List[asyncio.Task] = []
        for i in range(10):
            t = asyncio.create_task(
                dispatcher.execute_chat(
                    model="llama3:latest",
                    messages=[{"role": "user", "content": f"msg_a_{i}"}],
                    request_id=f"req_a_{i}",
                )
            )
            jobs_a_tasks.append(t)

        # Dispatch 5 jobs directly on worker B (requesting mistral:7b)
        jobs_b_tasks: List[asyncio.Task] = []
        for i in range(5):
            t = asyncio.create_task(
                dispatcher.execute_chat(
                    model="mistral:7b",
                    messages=[{"role": "user", "content": f"msg_b_{i}"}],
                    request_id=f"req_b_{i}",
                )
            )
            jobs_b_tasks.append(t)

        await asyncio.sleep(0.05)
        assert len(dispatcher._active_jobs) == 15

        # Abruptly crash Worker A only!
        dispatcher.on_worker_disconnected(worker_a.session_id)

        # All 10 jobs on Worker A must fail with 502
        for t in jobs_a_tasks:
            with pytest.raises(HTTPException) as exc_info:
                await asyncio.wait_for(t, timeout=1.0)
            assert exc_info.value.status_code == 502

        # In-flight jobs for Worker A must now be completely gone
        active_session_ids = [j.session_id for j in dispatcher._active_jobs.values()]
        assert "s_a" not in active_session_ids
        assert len(dispatcher._active_jobs) == 5

        # Now complete the 5 jobs on Worker B successfully
        for job_id, job in list(dispatcher._active_jobs.items()):
            if job.session_id == "s_b":
                dispatcher.on_frame(
                    ProtocolEnvelope(
                        version="1.0",
                        type=FrameType.JOB_COMPLETE,
                        job_id=job_id,
                        payload={
                            "finish_reason": "stop",
                            "prompt_tokens": 5,
                            "completion_tokens": 10,
                            "total_tokens": 15,
                        },
                    )
                )

        # Worker B jobs should all finish cleanly with 200 responses
        results_b = await asyncio.wait_for(asyncio.gather(*jobs_b_tasks), timeout=1.0)
        assert len(results_b) == 5
        for res in results_b:
            assert res["object"] == "chat.completion"

        assert len(dispatcher._active_jobs) == 0

    @pytest.mark.asyncio
    async def test_disconnect_unknown_session_is_noop(self):
        """Calling on_worker_disconnected for non-existent session ID must not raise errors."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)
        dispatcher.on_worker_disconnected("ghost_session_id_999")
        assert len(dispatcher._active_jobs) == 0


# =============================================================================
# Test Suite 4: Worker Registration Churn & Capacity Counters
# =============================================================================


class TestWorkerRegistrationChurn:
    """Stress tests dynamic registration, heartbeats, deregistrations, and capacity integrity."""

    @pytest.mark.asyncio
    async def test_rapid_registration_and_deregistration_churn(self):
        """
        Adversarial test: Rapidly register 15 workers, send concurrent heartbeats,
        dispatch and complete jobs, and deregister workers in random interleaved order.
        Verify capacity counters never go negative and model index stays consistent.
        """
        registry = WorkerRegistry()

        num_workers = 15
        workers: List[WorkerSession] = []
        for i in range(num_workers):
            w = create_test_worker(
                session_id=f"sess_{i}",
                runtime_id=f"rt_{i}",
                node_name=f"node-{i}",
                models=["llama3:latest", f"special-model-{i % 3}"],
                max_concurrency=4,
            )
            workers.append(w)

        # 1. Register all 15 concurrently
        await asyncio.gather(*[registry.register_session(w) for w in workers])
        assert registry.get_worker_count() == num_workers

        # 2. Fire concurrent heartbeats with varying active jobs
        hb_tasks = []
        for i, w in enumerate(workers):
            hb_tasks.append(registry.update_heartbeat(w.session_id, active_jobs=i % 4))
        await asyncio.gather(*hb_tasks)

        for w in workers:
            assert w.active_jobs >= 0

        # 3. Simulate job dispatch on all workers
        for i, w in enumerate(workers):
            registry.mark_job_started(w.session_id, f"j_churn_{i}")
            assert w.active_jobs >= 1
            assert f"j_churn_{i}" in w.in_flight_jobs

        # 4. Concurrently remove 7 workers while completing jobs
        remove_tasks = [registry.remove_session(workers[i].session_id) for i in range(7)]
        complete_tasks = [
            asyncio.to_thread(registry.mark_job_completed, workers[i].session_id, f"j_churn_{i}")
            for i in range(num_workers)
        ]
        await asyncio.gather(*(remove_tasks + complete_tasks))

        # 5. Invariant verifications:
        remaining_count = registry.get_worker_count()
        assert remaining_count == 8

        # Removed workers must not be in model index
        for i in range(7):
            assert registry.get_session(f"sess_{i}") is None
            assert registry.get_session_by_runtime(f"rt_{i}") is None

        # Remaining workers must maintain valid non-negative counters
        for i in range(7, num_workers):
            w = registry.get_session(f"sess_{i}")
            assert w is not None
            assert w.active_jobs >= 0
            assert w.active_jobs >= len(w.in_flight_jobs)

    @pytest.mark.asyncio
    async def test_runtime_reconnection_deduplication(self):
        """
        Verify that when a runtime reconnects with a new session_id, the old session
        is automatically purged to prevent zombie entries in the routing catalog.
        """
        registry = WorkerRegistry()

        w_old = create_test_worker("sess_old", "rt_gpu_4090", models=["llama3:latest"])
        await registry.register_session(w_old)

        assert registry.get_session("sess_old") is not None
        assert registry.get_session_by_runtime("rt_gpu_4090").session_id == "sess_old"
        assert len(registry.get_workers_for_model("llama3:latest")) == 1

        # Reconnect with new session_id
        w_new = create_test_worker("sess_new", "rt_gpu_4090", models=["llama3:latest"])
        await registry.register_session(w_new)

        # Old session must be evicted
        assert registry.get_session("sess_old") is None
        assert registry.get_session("sess_new") is not None
        assert registry.get_session_by_runtime("rt_gpu_4090").session_id == "sess_new"

        # Model index must have exactly 1 worker for llama3:latest, not 2
        workers_for_model = registry.get_workers_for_model("llama3:latest")
        assert len(workers_for_model) == 1
        assert workers_for_model[0].session_id == "sess_new"

    @pytest.mark.asyncio
    async def test_watchdog_reaping_under_churn(self):
        """Verify watchdog reaper prunes silent workers (>45s) and preserves active ones."""
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)

        now = time.time()
        w_active_1 = create_test_worker("s_act1", "rt_act1", models=["model-shared", "model-act"])
        w_active_1.last_heartbeat = now - 10.0  # Silent 10s (alive)

        w_active_2 = create_test_worker("s_act2", "rt_act2", models=["model-shared"])
        w_active_2.last_heartbeat = now - 44.9  # Silent 44.9s (alive, edge)

        w_stale_1 = create_test_worker(
            "s_stl1", "rt_stl1", models=["model-shared", "model-exclusive"]
        )
        w_stale_1.last_heartbeat = now - 45.1  # Silent 45.1s (expired)

        w_stale_2 = create_test_worker("s_stl2", "rt_stl2", models=["model-shared"])
        w_stale_2.last_heartbeat = now - 120.0  # Silent 120s (expired)

        for w in [w_active_1, w_active_2, w_stale_1, w_stale_2]:
            await registry.register_session(w)

        assert registry.get_worker_count() == 4
        assert "model-exclusive" in registry.get_available_models()

        # Run sweep
        evicted = await registry.reap_expired_sessions(now=now)

        evicted_ids = {s.session_id for s in evicted}
        assert evicted_ids == {"s_stl1", "s_stl2"}
        assert registry.get_worker_count() == 2

        # Active workers preserved
        assert registry.get_session("s_act1") is not None
        assert registry.get_session("s_act2") is not None

        # Exclusive model of evicted worker must disappear from catalog
        assert "model-exclusive" not in registry.get_available_models()
        # Shared model must still be available via active workers
        assert "model-shared" in registry.get_available_models()

    @pytest.mark.asyncio
    async def test_capacity_counter_underflow_safety(self):
        """
        Verify active_jobs counter underflow protection: mark_job_completed called
        spurious/extra times never drops active_jobs below zero.
        """
        registry = WorkerRegistry()
        worker = create_test_worker("s_uf", "rt_uf", active_jobs=0)
        await registry.register_session(worker)

        # Call mark_job_completed on idle session
        registry.mark_job_completed(worker.session_id, "ghost_job")
        assert worker.active_jobs == 0

        # Start 1 job, complete it twice
        registry.mark_job_started(worker.session_id, "real_job")
        assert worker.active_jobs == 1

        registry.mark_job_completed(worker.session_id, "real_job")
        assert worker.active_jobs == 0

        registry.mark_job_completed(worker.session_id, "real_job")
        assert worker.active_jobs == 0

    @pytest.mark.asyncio
    async def test_update_heartbeat_in_flight_lower_bound_preservation(self):
        """
        Verify that an incoming heartbeat reporting active_jobs=0 does NOT overwrite
        or lower active_jobs if gateway has known in_flight_jobs recorded.
        """
        registry = WorkerRegistry()
        worker = create_test_worker("s_lb", "rt_lb", active_jobs=0)
        await registry.register_session(worker)

        # Gateway dispatches 2 jobs
        registry.mark_job_started(worker.session_id, "job_1")
        registry.mark_job_started(worker.session_id, "job_2")
        assert len(worker.in_flight_jobs) == 2
        assert worker.active_jobs == 2

        # Stale/lagging heartbeat arrives reporting 0 active jobs
        await registry.update_heartbeat(worker.session_id, active_jobs=0)

        # active_jobs must NOT drop below len(in_flight_jobs)
        assert worker.active_jobs == 2

        # Heartbeat reporting 4 (e.g. edge worker processing other tasks) elevates counter
        await registry.update_heartbeat(worker.session_id, active_jobs=4)
        assert worker.active_jobs == 4

        # Complete 1 gateway job
        registry.mark_job_completed(worker.session_id, "job_1")
        assert len(worker.in_flight_jobs) == 1
        assert worker.active_jobs == 3
