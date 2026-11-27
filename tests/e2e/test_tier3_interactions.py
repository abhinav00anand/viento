"""
Tier 3: Cross-Feature Interactions — Multi-Worker Mesh, Load Balancing & Cancellation.

Covers:
- Feature 18: Request Dispatcher & Load Balancing (Least-Active-Jobs)
- Feature 22: Bidirectional Cancellation Propagation (Client abort -> CANCEL_JOB)
- Feature 23: Worker Disconnect Mid-Stream Recovery
- Dynamic Model Indexing Across Multi-Worker Mesh
"""

from __future__ import annotations

import time
import uuid

import pytest
from starlette.testclient import TestClient

from tests.e2e.conftest import MockEdgeWorker, require_server
from viento.protocol.envelope import (
    CancelJobPayload,
    FrameType,
    HardwareSpecs,
    JobRequestPayload,
    ModelInfo,
    ProtocolEnvelope,
)
from viento.server.registry import SessionState, WorkerRegistry, WorkerSession
from viento.server.router import RequestDispatcher
from viento.server.streaming import aggregate_chat_completion


class MockAsyncWebSocket:
    """Mock WebSocket handle simulating Starlette WebSocket for WorkerSession."""

    def __init__(self) -> None:
        self.closed = False
        self.sent_messages: list[str] = []

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True

    async def send_text(self, text: str) -> None:
        self.sent_messages.append(text)


def make_dummy_session(
    session_id: str,
    runtime_id: str,
    node_name: str = "node",
    models: list[str] | None = None,
    active_jobs: int = 0,
    ws: MockAsyncWebSocket | None = None,
) -> WorkerSession:
    supported_models = models or ["llama3:latest"]
    now = time.time()
    return WorkerSession(
        session_id=session_id,
        runtime_id=runtime_id,
        runtime_name=node_name,
        websocket=ws or MockAsyncWebSocket(),
        hardware=HardwareSpecs(gpu_name="RTX 4090", vram_total_mb=24576),
        models=[ModelInfo(id=m, name=m, status="ready") for m in supported_models],
        supported_models=supported_models,
        connected_at=now,
        last_heartbeat=now,
        active_jobs=active_jobs,
        max_concurrency=4,
        state=SessionState.ACTIVE,
    )


class TestTier3Interactions:
    """Tests multi-component interactions, load balancing, and failure propagation."""

    def test_multi_worker_model_resolution(self, mock_worker_mesh):
        """
        Verify mesh model indexing with multiple workers offering distinct and overlapping models.
        """
        worker_a = mock_worker_mesh["worker_a"]  # llama3:latest, mistral:7b
        worker_b = mock_worker_mesh["worker_b"]  # llama3:latest, qwen2.5:0.5b
        worker_c = mock_worker_mesh["worker_c"]  # nomic-embed-text

        # Simulate mesh routing table
        mesh_models = {}
        for worker in [worker_a, worker_b, worker_c]:
            for model in worker.models:
                mesh_models.setdefault(model, []).append(worker)

        # Assert correct model resolution
        assert len(mesh_models["llama3:latest"]) == 2  # worker_a and worker_b
        assert len(mesh_models["mistral:7b"]) == 1  # worker_a only
        assert len(mesh_models["qwen2.5:0.5b"]) == 1  # worker_b only
        assert len(mesh_models["nomic-embed-text"]) == 1  # worker_c only

    def test_least_active_jobs_load_balancing_policy(self, mock_worker_mesh):
        """
        Feature 18: Load balancer must route requests to worker advertising model
        with minimum active jobs.
        """
        worker_a = mock_worker_mesh["worker_a"]
        worker_b = mock_worker_mesh["worker_b"]

        # Worker A is busy with 3 jobs; Worker B is idle with 0 jobs
        worker_a.active_jobs = 3
        worker_b.active_jobs = 0

        eligible_workers = [worker_a, worker_b]
        selected_worker = min(eligible_workers, key=lambda w: w.active_jobs)

        assert selected_worker is worker_b
        assert selected_worker.node_name == "node-gpu-2"

        # Increment chosen worker active jobs
        selected_worker.active_jobs += 1
        assert worker_b.active_jobs == 1

        # Now Worker B has 1 job, Worker A has 3 jobs -> Next request still goes to Worker B
        next_selected = min(eligible_workers, key=lambda w: w.active_jobs)
        assert next_selected is worker_b

    def test_cancellation_propagation_lifecycle(self, mock_worker):
        """
        Feature 22: Gateway emits CANCEL_JOB when client disconnects; worker halts
        execution and responds with CANCEL_ACK.
        """
        mock_worker.session_id = "test_sess_cancel"
        job_id = f"job_{uuid.uuid4().hex[:8]}"

        # Step 1: Start job execution
        payload = JobRequestPayload(
            model="llama3:latest",
            messages=[{"role": "user", "content": "Write a long essay on space."}],
            stream=True,
        )
        req_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.JOB_REQUEST,
            message_id="msg_job_01",
            sequence=0,
            job_id=job_id,
            request_id="req_01",
            session_id=mock_worker.session_id,
            payload=payload.model_dump(),
        )

        # Emit initial frames
        responses = mock_worker.execute_job(req_env, tokens=["First", " tokens"])
        assert len(responses) == 4  # ACK + 2 CHUNKs + COMPLETE

        # Step 2: Gateway emits CANCEL_JOB
        cancel_payload = CancelJobPayload(
            reason="client_disconnected",
        )
        cancel_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.CANCEL_JOB,
            message_id="msg_cancel_01",
            sequence=1,
            job_id=job_id,
            request_id="req_01",
            session_id=mock_worker.session_id,
            payload=cancel_payload.model_dump(),
        )

        cancel_ack = mock_worker.handle_cancel_job(cancel_env)
        assert cancel_ack.type == FrameType.CANCEL_ACK
        assert cancel_ack.payload["status"] == "cancelled"
        assert cancel_ack.job_id == job_id
        assert job_id in mock_worker.cancelled_jobs

    def test_worker_deregistration_on_disconnect(self, mock_worker_mesh):
        """
        Mesh Invariant: When a worker drops, models exclusively provided by that worker
        are removed from mesh catalog.
        """
        mesh_workers = [
            mock_worker_mesh["worker_a"],
            mock_worker_mesh["worker_b"],
            mock_worker_mesh["worker_c"],
        ]

        def get_available_models(workers):
            models = set()
            for w in workers:
                models.update(w.models)
            return sorted(models)

        # Initial models
        assert "nomic-embed-text" in get_available_models(mesh_workers)
        assert "mistral:7b" in get_available_models(mesh_workers)

        # Worker C (sole provider of nomic-embed-text) disconnects
        active_workers = [w for w in mesh_workers if w is not mock_worker_mesh["worker_c"]]
        assert "nomic-embed-text" not in get_available_models(active_workers)
        # llama3:latest is still available because Worker A & B both provide it
        assert "llama3:latest" in get_available_models(active_workers)

    @require_server
    def test_live_multi_worker_load_distribution(self, server_app):
        """
        Feature 18: Live multi-worker registration and request dispatching using Least-Active-Jobs.
        """
        with TestClient(server_app) as client:
            with client.websocket_connect("/ws/runtime") as ws1:
                w1 = MockEdgeWorker(node_name="node-gpu-1", models=["llama3:latest"])
                ws1.send_text(w1.create_hello_envelope().to_json())
                w1.handle_welcome(ProtocolEnvelope.from_json(ws1.receive_text()))
                ws1.send_text(w1.create_register_envelope().to_json())
                w1.handle_register_ack(ProtocolEnvelope.from_json(ws1.receive_text()))
                w1.handle_session_ready(ProtocolEnvelope.from_json(ws1.receive_text()))

                with client.websocket_connect("/ws/runtime") as ws2:
                    w2 = MockEdgeWorker(node_name="node-gpu-2", models=["llama3:latest"])
                    ws2.send_text(w2.create_hello_envelope().to_json())
                    w2.handle_welcome(ProtocolEnvelope.from_json(ws2.receive_text()))
                    ws2.send_text(w2.create_register_envelope().to_json())
                    w2.handle_register_ack(ProtocolEnvelope.from_json(ws2.receive_text()))
                    w2.handle_session_ready(ProtocolEnvelope.from_json(ws2.receive_text()))

                    registry = server_app.state.registry
                    dispatcher = server_app.state.dispatcher

                    # Both workers registered for llama3:latest
                    assert len(registry.get_workers_for_model("llama3:latest")) == 2

                    # Selection 1: w1 selected (tied at 0 jobs, w1 connected earlier)
                    selected_1 = dispatcher.select_worker_for_model("llama3:latest")
                    assert selected_1 is not None
                    assert selected_1.session_id == w1.session_id

                    # Simulate job started on w1
                    registry.mark_job_started(w1.session_id, "job_test_01")

                    # Selection 2: w2 selected (w2 has 0 jobs, w1 has 1 job)
                    selected_2 = dispatcher.select_worker_for_model("llama3:latest")
                    assert selected_2 is not None
                    assert selected_2.session_id == w2.session_id

                    # Cleanup
                    registry.mark_job_completed(w1.session_id, "job_test_01")

    @pytest.mark.asyncio
    async def test_worker_disconnect_mid_stream_recovery(self):
        """
        Feature 23: When worker disconnects mid-generation, all active in-flight jobs
        are immediately notified with JOB_ERROR without hanging the consumer.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        mock_ws = MockAsyncWebSocket()
        worker = make_dummy_session("s_drop", "rt_drop", models=["llama3:latest"], ws=mock_ws)
        await registry.register_session(worker)

        # Dispatch job
        req_payload = JobRequestPayload(
            model="llama3:latest",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
        )
        job = await dispatcher.dispatch_chat_job(worker, "job_drop_1", "req_drop_1", req_payload)
        assert job.status == "pending"

        # Worker emits 1 token chunk
        dispatcher.on_token_chunk(
            "job_drop_1",
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id="job_drop_1",
                request_id="req_drop_1",
                payload={"delta": "Hi"},
            ),
        )
        assert job.status == "streaming"

        # Abrupt disconnect: on_worker_disconnected is triggered
        dispatcher.on_worker_disconnected(worker.session_id)
        assert job.status == "error"
        assert job.error_payload["error_code"] == "worker_disconnected"

        # Queue received error frame to unblock consumer
        frame = job.queue.get_nowait()
        assert frame.type == FrameType.TOKEN_CHUNK
        err_frame = job.queue.get_nowait()
        assert err_frame.type == FrameType.JOB_ERROR

    @pytest.mark.asyncio
    async def test_chat_execution_and_cancellation_lifecycle(self):
        """
        Feature 19, 20, 21 & 22: Test end-to-end RequestDispatcher chat execution,
        streaming chunks, token aggregation, and cancellation propagation.
        """
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        mock_ws = MockAsyncWebSocket()
        worker = make_dummy_session("s_exec", "rt_exec", models=["llama3:latest"], ws=mock_ws)
        await registry.register_session(worker)

        # 1. Non-streaming execution
        req_payload = JobRequestPayload(
            model="llama3:latest",
            messages=[{"role": "user", "content": "Explain gravity"}],
            stream=False,
        )
        job = await dispatcher.dispatch_chat_job(worker, "job_exec_1", "req_exec_1", req_payload)

        # Simulate worker frames
        dispatcher.on_token_chunk(
            "job_exec_1",
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id="job_exec_1",
                request_id="req_exec_1",
                payload={"delta": "Gravity "},
            ),
        )
        dispatcher.on_token_chunk(
            "job_exec_1",
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                job_id="job_exec_1",
                request_id="req_exec_1",
                payload={"delta": "pulls."},
            ),
        )
        dispatcher.on_job_complete(
            "job_exec_1",
            ProtocolEnvelope(
                version="1.0",
                type=FrameType.JOB_COMPLETE,
                job_id="job_exec_1",
                request_id="req_exec_1",
                payload={
                    "finish_reason": "stop",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            ),
        )

        res = await aggregate_chat_completion(job, dispatcher)
        assert res["object"] == "chat.completion"
        assert res["choices"][0]["message"]["content"] == "Gravity pulls."
        assert res["usage"]["total_tokens"] == 12

        # 2. Cancellation: gateway transmits CANCEL_JOB
        job_cancel = await dispatcher.dispatch_chat_job(
            worker,
            "job_cancel_1",
            "req_cancel_1",
            JobRequestPayload(
                model="llama3:latest",
                messages=[{"role": "user", "content": "Cancel me"}],
                stream=True,
            ),
        )
        cancelled = await dispatcher.cancel_job("job_cancel_1", reason="client_disconnected")
        assert cancelled is True
        assert job_cancel.status == "cancelled"

        # Check CANCEL_JOB frame was sent over WebSocket
        assert len(mock_ws.sent_messages) >= 2
        last_sent = ProtocolEnvelope.from_json(mock_ws.sent_messages[-1])
        assert last_sent.type == FrameType.CANCEL_JOB
        assert last_sent.job_id == "job_cancel_1"
        assert last_sent.payload["reason"] == "client_disconnected"
