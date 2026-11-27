"""
Stress & Adversarial Test Suite.

Adversarial empirical testing targeting:
1. WorkerRegistry under high concurrency, rapid churn, and multi-worker registrations.
2. Least-Active-Jobs load balancing selection:
   - Worker selection with multiple nodes offering the same model.
   - Dynamic catalog updates when a worker disconnects or is evicted.
   - Tag fallback (e.g., 'llama3' <-> 'llama3:latest').
3. 45-second heartbeat eviction watchdog:
   - Silent workers exceeding 45s must be evicted.
   - Active workers pulsing heartbeats (<15s) must stay healthy.
   - Millisecond boundary sensitivity (44.99s vs 45.01s).
   - Watchdog loop resilience to slow or hanging WebSocket closures.
4. Health probes /healthz, /readyz, and /status:
   - Accurate capacity and worker counts.
   - Readiness states during lifecycle shifts.
   - Concurrency stress during live node churn.
"""

from __future__ import annotations

import asyncio
import sys
import time
from typing import List, Optional

# Windows Python 3.14 ujson DLL workaround
try:
    import ujson  # noqa: F401
except ImportError:
    sys.modules["ujson"] = None

import pytest
from pydantic import SecretStr
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from viento.protocol.envelope import (
    FrameType,
    HardwareSpecs,
    HeartbeatPayload,
    HelloPayload,
    ModelInfo,
    ProtocolEnvelope,
    RegisterPayload,
)
from viento.server.app import create_app
from viento.server.config import ServerConfig
from viento.server.registry import SessionState, WorkerRegistry, WorkerSession
from viento.server.router import RequestDispatcher

# =============================================================================
# Test Doubles & Mocks
# =============================================================================


class MockAsyncWebSocket:
    """Mock WebSocket handle simulating Starlette WebSocket for WorkerSession."""

    def __init__(self, hang_seconds: float = 0.0, fail_close: bool = False) -> None:
        self.closed = False
        self.close_code: Optional[int] = None
        self.close_reason: Optional[str] = None
        self.hang_seconds = hang_seconds
        self.fail_close = fail_close
        self.sent_messages: List[str] = []

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.hang_seconds > 0:
            await asyncio.sleep(self.hang_seconds)
        if self.fail_close:
            raise ConnectionResetError("Simulated TCP reset during close")
        self.closed = True
        self.close_code = code
        self.close_reason = reason

    async def send_text(self, text: str) -> None:
        self.sent_messages.append(text)


def make_dummy_session(
    session_id: str,
    runtime_id: str,
    node_name: str = "node",
    models: Optional[List[str]] = None,
    active_jobs: int = 0,
    last_heartbeat: Optional[float] = None,
    ws: Optional[MockAsyncWebSocket] = None,
) -> WorkerSession:
    """Helper to instantiate a valid WorkerSession."""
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
        last_heartbeat=last_heartbeat if last_heartbeat is not None else now,
        active_jobs=active_jobs,
        max_concurrency=4,
        state=SessionState.ACTIVE,
    )


# =============================================================================
# 1. WorkerRegistry High Concurrency & Multi-Worker Registrations
# =============================================================================


class TestWorkerRegistryConcurrency:
    """Stress tests verifying thread-safety and race immunity of WorkerRegistry."""

    @pytest.mark.asyncio
    async def test_concurrent_registration_100_workers(self):
        """Register 100 unique workers concurrently without race conditions."""
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)

        async def register_worker(i: int):
            # Staggered models: 50 offer model-A, 50 offer model-B, 30 offer model-C
            models = []
            if i % 2 == 0:
                models.append("model-A")
            if i % 2 == 1:
                models.append("model-B")
            if i % 3 == 0:
                models.append("model-C")

            sess = make_dummy_session(
                session_id=f"sess_{i:03d}",
                runtime_id=f"rt_{i:03d}",
                node_name=f"worker-{i}",
                models=models,
            )
            await registry.register_session(sess)

        # Execute 100 registrations concurrently
        await asyncio.gather(*(register_worker(i) for i in range(100)))

        assert registry.get_worker_count() == 100
        assert len(registry.list_active_workers()) == 100

        # Verify model indexing counts
        model_a_workers = registry.get_workers_for_model("model-A")
        model_b_workers = registry.get_workers_for_model("model-B")
        model_c_workers = registry.get_workers_for_model("model-C")

        assert len(model_a_workers) == 50
        assert len(model_b_workers) == 50
        assert len(model_c_workers) == 34  # 0, 3, 6 ... 99 -> 34 items

        available_models = registry.get_available_models()
        assert available_models == ["model-A", "model-B", "model-C"]

    @pytest.mark.asyncio
    async def test_concurrent_reconnections_superseding_old_sessions(self):
        """
        When workers disconnect and reconnect with the SAME runtime_id but new session_id,
        the registry must cleanly purge the old session without ghost entries or model index leaks.
        """
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)

        # 1. Initial 50 workers
        for i in range(50):
            sess = make_dummy_session(
                session_id=f"sess_orig_{i}",
                runtime_id=f"rt_stable_{i}",
                models=["shared-model"],
            )
            await registry.register_session(sess)

        assert registry.get_worker_count() == 50
        assert len(registry.get_workers_for_model("shared-model")) == 50

        # 2. Concurrently reconnect all 50 workers with NEW session IDs
        async def reconnect_worker(i: int):
            new_sess = make_dummy_session(
                session_id=f"sess_new_{i}",
                runtime_id=f"rt_stable_{i}",
                models=["shared-model"],
            )
            await registry.register_session(new_sess)

        await asyncio.gather(*(reconnect_worker(i) for i in range(50)))

        # Must still be exactly 50 workers, not 100
        assert registry.get_worker_count() == 50
        workers_for_model = registry.get_workers_for_model("shared-model")
        assert len(workers_for_model) == 50

        # All session IDs in model index must be the new session IDs
        for w in workers_for_model:
            assert w.session_id.startswith("sess_new_")

        # Old sessions must not exist
        for i in range(50):
            assert registry.get_session(f"sess_orig_{i}") is None
            assert registry.get_session(f"sess_new_{i}") is not None
            assert registry.get_session_by_runtime(f"rt_stable_{i}").session_id == f"sess_new_{i}"

    @pytest.mark.asyncio
    async def test_interleaved_concurrent_registration_and_deregistration(self):
        """
        Interleaved concurrent registrations and removals must leave the registry
        in a completely consistent, uncorrupted state.
        """
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)

        async def worker_lifecycle(i: int):
            sess = make_dummy_session(
                session_id=f"sess_churn_{i}",
                runtime_id=f"rt_churn_{i}",
                models=[f"model_{i % 5}"],
            )
            await registry.register_session(sess)
            await asyncio.sleep(0.005)  # brief yield
            if i % 2 == 0:
                # Half of the workers disconnect
                await registry.remove_session(sess.session_id, reason="normal_quit")

        await asyncio.gather(*(worker_lifecycle(i) for i in range(60)))

        # Exactly 30 workers (odd indices) should remain
        assert registry.get_worker_count() == 30

        # Verify internal index integrity: all indexed sessions exist in primary dict
        for model in registry.get_available_models():
            workers = registry.get_workers_for_model(model)
            for w in workers:
                assert registry.get_session(w.session_id) is not None
                assert int(w.session_id.split("_")[-1]) % 2 == 1

    @pytest.mark.asyncio
    async def test_concurrent_heartbeat_updates(self):
        """Concurrent heartbeat pulses update timestamp and active jobs safely."""
        registry = WorkerRegistry()
        sess = make_dummy_session("sess_hb", "rt_hb")
        await registry.register_session(sess)

        async def pulse_heartbeat(active_jobs: int):
            success = await registry.update_heartbeat(
                "sess_hb",
                metrics={"load": active_jobs},
                active_jobs=active_jobs,
            )
            assert success is True

        await asyncio.gather(*(pulse_heartbeat(j) for j in range(20)))

        retrieved = registry.get_session("sess_hb")
        assert retrieved is not None
        assert retrieved.last_heartbeat > 0
        assert retrieved.active_jobs in range(20)

        # Updating non-existent session returns False gracefully
        missing_result = await registry.update_heartbeat("sess_nonexistent")
        assert missing_result is False


# =============================================================================
# 2. Least-Active-Jobs Load Balancing Selection
# =============================================================================


class TestLeastActiveJobsLoadBalancing:
    """Stress tests verifying Least-Active-Jobs dispatching algorithm."""

    @pytest.mark.asyncio
    async def test_least_active_jobs_multi_worker_selection(self):
        """Dispatcher strictly routes to the worker advertising the model with minimum active jobs."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        # 4 workers advertising "llama3:8b" with varying active_jobs
        w1 = make_dummy_session("s1", "rt1", models=["llama3:8b"], active_jobs=5)
        w2 = make_dummy_session("s2", "rt2", models=["llama3:8b"], active_jobs=2)
        w3 = make_dummy_session("s3", "rt3", models=["llama3:8b"], active_jobs=0)
        w4 = make_dummy_session("s4", "rt4", models=["llama3:8b"], active_jobs=3)

        for w in [w1, w2, w3, w4]:
            await registry.register_session(w)

        # Selection 1: w3 has 0 jobs
        selected = dispatcher.select_worker_for_model("llama3:8b")
        assert selected is not None
        assert selected.session_id == "s3"

        # Simulate job starting on w3 -> active_jobs becomes 1
        registry.mark_job_started("s3", "job_01")
        assert w3.active_jobs == 1

        # Selection 2: w3 now has 1 job (still minimum since w2 has 2, w4 has 3, w1 has 5)
        selected_2 = dispatcher.select_worker_for_model("llama3:8b")
        assert selected_2 is not None
        assert selected_2.session_id == "s3"

        # Simulate second job starting on w3 -> active_jobs becomes 2
        registry.mark_job_started("s3", "job_02")
        assert w3.active_jobs == 2

        # Selection 3: w2 and w3 are tied at 2 jobs (w4=3, w1=5)
        selected_3 = dispatcher.select_worker_for_model("llama3:8b")
        assert selected_3 is not None
        assert selected_3.session_id in ("s2", "s3")

        # Mark job finished on w1: 5 -> 4
        registry.mark_job_completed("s1", "job_x")
        assert w1.active_jobs == 4

        # Unknown model returns None
        assert dispatcher.select_worker_for_model("unknown-model-xyz") is None

    @pytest.mark.asyncio
    async def test_dynamic_catalog_updates_on_disconnect(self):
        """When workers disconnect or are evicted, the catalog and routing table update immediately."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        # Worker A provides unique model-A and shared model
        # Worker B provides unique model-B and shared model
        wa = make_dummy_session("s_a", "rt_a", models=["model-A", "model-shared"])
        wb = make_dummy_session("s_b", "rt_b", models=["model-B", "model-shared"])
        await registry.register_session(wa)
        await registry.register_session(wb)

        # Both workers registered
        assert registry.get_available_models() == ["model-A", "model-B", "model-shared"]
        assert dispatcher.select_worker_for_model("model-A").session_id == "s_a"
        assert dispatcher.select_worker_for_model("model-B").session_id == "s_b"

        # Worker A disconnects
        await registry.remove_session("s_a", reason="worker_shutdown")

        # model-A must vanish from available models immediately
        assert registry.get_available_models() == ["model-B", "model-shared"]
        assert dispatcher.select_worker_for_model("model-A") is None

        # model-shared must now route exclusively to Worker B
        shared_worker = dispatcher.select_worker_for_model("model-shared")
        assert shared_worker is not None
        assert shared_worker.session_id == "s_b"

        # Worker B disconnects
        await registry.remove_session("s_b", reason="worker_shutdown")
        assert registry.get_available_models() == []
        assert dispatcher.select_worker_for_model("model-shared") is None

    @pytest.mark.asyncio
    async def test_evicted_or_inactive_workers_not_selected(self):
        """Workers with state other than ACTIVE must never be selected by dispatcher."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        w = make_dummy_session("s_inactive", "rt_inactive", models=["model-test"])
        await registry.register_session(w)

        # Active worker is selectable
        assert dispatcher.select_worker_for_model("model-test") is not None

        # Manually alter state to simulate pre-removal/evicted state
        w.state = SessionState.EVICTED
        assert dispatcher.select_worker_for_model("model-test") is None

        w.state = SessionState.CONNECTING
        assert dispatcher.select_worker_for_model("model-test") is None

    @pytest.mark.asyncio
    async def test_model_tag_normalization_fallback(self):
        """Verify tag normalization fallback: 'llama3' <-> 'llama3:latest'."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        # Worker 1 advertises 'llama3:latest'
        w1 = make_dummy_session("s_tag1", "rt_tag1", models=["llama3:latest"])
        # Worker 2 advertises 'mistral' (untagged)
        w2 = make_dummy_session("s_tag2", "rt_tag2", models=["mistral"])

        await registry.register_session(w1)
        await registry.register_session(w2)

        # Exact match
        assert dispatcher.select_worker_for_model("llama3:latest").session_id == "s_tag1"
        assert dispatcher.select_worker_for_model("mistral").session_id == "s_tag2"

        # Fallback without tag (llama3 -> llama3:latest)
        assert dispatcher.select_worker_for_model("llama3").session_id == "s_tag1"

        # Fallback with tag (mistral:latest -> mistral)
        assert dispatcher.select_worker_for_model("mistral:latest").session_id == "s_tag2"


# =============================================================================
# 3. 45-Second Heartbeat Eviction Watchdog
# =============================================================================


class TestHeartbeatEvictionWatchdog:
    """Stress tests verifying the 45-second heartbeat eviction threshold and reaper loop."""

    @pytest.mark.asyncio
    async def test_silent_worker_exceeding_45s_evicted(self):
        """Silent worker exceeding 45.0s is evicted, active worker (<15s) stays healthy."""
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)
        now = time.time()

        ws_silent = MockAsyncWebSocket()
        ws_active = MockAsyncWebSocket()

        # Silent worker: last heartbeat 45.1s ago
        w_silent = make_dummy_session(
            "s_silent",
            "rt_silent",
            models=["model-silent"],
            last_heartbeat=now - 45.1,
            ws=ws_silent,
        )
        # Active worker: last heartbeat 10.0s ago
        w_active = make_dummy_session(
            "s_active",
            "rt_active",
            models=["model-active"],
            last_heartbeat=now - 10.0,
            ws=ws_active,
        )

        await registry.register_session(w_silent)
        await registry.register_session(w_active)

        # Trigger reaper sweep
        evicted = await registry.reap_expired_sessions(now=now)

        assert len(evicted) == 1
        assert evicted[0].session_id == "s_silent"
        assert evicted[0].state == SessionState.EVICTED
        assert ws_silent.closed is True
        assert ws_silent.close_code == 1001  # WS_CLOSE_GOING_AWAY on heartbeat timeout
        assert ws_silent.close_reason == "heartbeat_timeout"

        # Active worker remains untouched
        assert registry.get_session("s_active") is not None
        assert w_active.state == SessionState.ACTIVE
        assert ws_active.closed is False
        assert registry.get_worker_count() == 1
        assert registry.get_available_models() == ["model-active"]

    @pytest.mark.asyncio
    async def test_reap_stale_workers_alias(self):
        """Verify reap_stale_workers() method evicted session IDs accurately."""
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)
        now = time.time()

        w_stale = make_dummy_session("s_stale", "rt_stale", last_heartbeat=now - 46.0)
        w_fresh = make_dummy_session("s_fresh", "rt_fresh", last_heartbeat=now - 5.0)

        await registry.register_session(w_stale)
        await registry.register_session(w_fresh)

        evicted_ids = await registry.reap_stale_workers(timeout_seconds=45.0)
        assert evicted_ids == ["s_stale"]
        assert registry.get_session("s_stale") is None
        assert registry.get_session("s_fresh") is not None

    @pytest.mark.asyncio
    async def test_exact_45s_threshold_boundary(self):
        """
        Verify exact sub-second boundary:
        - 44.99s: alive, not evicted.
        - 45.00s: alive, not evicted (<= 45.0s deadline).
        - 45.01s: dead, evicted (> 45.0s deadline).
        """
        now = time.time()

        # Worker at 44.99s
        w_alive = make_dummy_session("s_alive", "rt_alive", last_heartbeat=now - 44.99)
        assert w_alive.is_alive(timeout_seconds=45.0, now=now) is True

        # Worker at 45.00s
        w_boundary = make_dummy_session("s_boundary", "rt_boundary", last_heartbeat=now - 45.00)
        assert w_boundary.is_alive(timeout_seconds=45.0, now=now) is True

        # Worker at 45.01s
        w_expired = make_dummy_session("s_expired", "rt_expired", last_heartbeat=now - 45.01)
        assert w_expired.is_alive(timeout_seconds=45.0, now=now) is False

        # In registry sweep
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)
        await registry.register_session(w_alive)
        await registry.register_session(w_boundary)
        await registry.register_session(w_expired)

        evicted = await registry.reap_expired_sessions(now=now)
        evicted_ids = [e.session_id for e in evicted]

        assert "s_expired" in evicted_ids
        assert "s_alive" not in evicted_ids
        assert "s_boundary" not in evicted_ids

    @pytest.mark.asyncio
    async def test_live_watchdog_background_reaper_task(self):
        """Verify the background watchdog task runs and automatically evicts silent nodes."""
        # Use fast intervals for empirical validation
        registry = WorkerRegistry(
            heartbeat_timeout_seconds=0.3,
            reaper_interval_seconds=0.1,
        )
        ws_keepalive = MockAsyncWebSocket()
        ws_unresponsive = MockAsyncWebSocket()

        w_keepalive = make_dummy_session("s_keep", "rt_keep", ws=ws_keepalive)
        w_unresponsive = make_dummy_session("s_dead", "rt_dead", ws=ws_unresponsive)

        await registry.register_session(w_keepalive)
        await registry.register_session(w_unresponsive)

        await registry.start_watchdog()

        try:
            # Run for 0.6s: keepalive worker pulses heartbeats every 0.1s
            for _ in range(5):
                await asyncio.sleep(0.1)
                await registry.update_heartbeat("s_keep")

            # Unresponsive worker should now be evicted
            assert registry.get_session("s_dead") is None
            assert ws_unresponsive.closed is True

            # Pulsing worker should still be active
            assert registry.get_session("s_keep") is not None
            assert ws_keepalive.closed is False
        finally:
            await registry.stop_watchdog()

    @pytest.mark.asyncio
    async def test_reaper_bounded_timeout_on_hanging_websocket_close(self):
        """
        If a dropped edge node's WebSocket hangs during close(), the reaper
        must not hang the entire server gateway; it must be bounded by a safe timeout.
        """
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)
        now = time.time()

        # Mock WebSocket that hangs for 10 seconds on close
        hanging_ws = MockAsyncWebSocket(hang_seconds=10.0)
        w_hung = make_dummy_session(
            "s_hung",
            "rt_hung",
            last_heartbeat=now - 50.0,
            ws=hanging_ws,
        )
        await registry.register_session(w_hung)

        start_time = time.perf_counter()
        evicted = await registry.reap_expired_sessions(now=now)
        elapsed = time.perf_counter() - start_time

        # Registry has a 2.0s wait_for timeout on session.websocket.close()
        assert elapsed < 4.0, f"Reaper took too long: {elapsed:.2f}s (should be bounded <= 2s)"
        assert len(evicted) == 1
        assert evicted[0].session_id == "s_hung"
        assert registry.get_session("s_hung") is None


# =============================================================================
# 4. Health Probes /healthz, /readyz, /status Accuracy Under Load
# =============================================================================


class TestHealthProbesAccuracy:
    """Stress tests verifying health probes accurately reflect cluster capacity and worker count."""

    @pytest.fixture
    def test_client(self):
        """Fresh FastAPI app with lifespan initialized via TestClient context."""
        config = ServerConfig(host="127.0.0.1", port=8000)
        app = create_app(config)
        with TestClient(app) as client:
            yield client

    def test_healthz_reflects_dynamic_worker_and_model_counts(self, test_client):
        """Verify /healthz output changes dynamically as workers join and leave."""
        client = test_client

        # Baseline: 0 workers
        res = client.get("/healthz")
        assert res.status_code == 200
        data = res.json()
        assert data["workers_connected"] == 0
        assert data["models_available"] == []

        # Access registry directly from client.app.state
        registry: WorkerRegistry = client.app.state.registry

        # Add Worker 1 with 2 models
        loop = asyncio.new_event_loop()
        w1 = make_dummy_session("s1", "rt1", models=["llama3:8b", "deepseek-r1:7b"])
        loop.run_until_complete(registry.register_session(w1))

        res1 = client.get("/healthz")
        assert res1.status_code == 200
        data1 = res1.json()
        assert data1["workers_connected"] == 1
        assert data1["models_available"] == ["deepseek-r1:7b", "llama3:8b"]

        # Add Worker 2 with overlapping and new models
        w2 = make_dummy_session("s2", "rt2", models=["llama3:8b", "qwen2.5:14b"])
        loop.run_until_complete(registry.register_session(w2))

        res2 = client.get("/healthz")
        assert res2.status_code == 200
        data2 = res2.json()
        assert data2["workers_connected"] == 2
        assert data2["models_available"] == ["deepseek-r1:7b", "llama3:8b", "qwen2.5:14b"]

        # Evict Worker 1
        loop.run_until_complete(registry.remove_session("s1", reason="evicted"))

        res3 = client.get("/healthz")
        assert res3.status_code == 200
        data3 = res3.json()
        assert data3["workers_connected"] == 1
        assert data3["models_available"] == ["llama3:8b", "qwen2.5:14b"]
        loop.close()

    def test_readyz_reflects_lifecycle_readiness(self, test_client):
        """Verify /readyz returns 200 when ready, and 503 when is_ready is False."""
        client = test_client

        # Ready state
        client.app.state.is_ready = True
        res_ready = client.get("/readyz")
        assert res_ready.status_code == 200
        assert res_ready.json() == {"status": "ready"}

        # Unready state (e.g. during server shutdown)
        client.app.state.is_ready = False
        res_unready = client.get("/readyz")
        assert res_unready.status_code == 503
        data = res_unready.json()
        assert data["status"] == "not_ready"
        assert "reason" in data

    def test_status_endpoint_reports_aggregated_active_jobs(self, test_client):
        """Verify /status reports accurate total active jobs across all connected workers."""
        client = test_client
        registry: WorkerRegistry = client.app.state.registry

        loop = asyncio.new_event_loop()
        w1 = make_dummy_session("s1", "rt1", models=["m1"], active_jobs=3)
        w2 = make_dummy_session("s2", "rt2", models=["m2"], active_jobs=7)
        loop.run_until_complete(registry.register_session(w1))
        loop.run_until_complete(registry.register_session(w2))

        res = client.get("/status")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["workers_connected"] == 2
        assert data["active_jobs"] == 10  # 3 + 7
        assert data["models_available"] == ["m1", "m2"]
        assert "uptime_seconds" in data
        loop.close()

    def test_concurrent_health_probes_hammer(self, test_client):
        """Concurrently hit /healthz, /readyz, and /status with 50 requests under load."""
        import concurrent.futures

        client = test_client
        endpoints = ["/healthz", "/readyz", "/status"]

        def hit_endpoint(ep: str):
            res = client.get(ep)
            assert res.status_code == 200
            return res.json()

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [
                executor.submit(hit_endpoint, endpoints[i % len(endpoints)]) for i in range(60)
            ]
            for f in concurrent.futures.as_completed(futures):
                result = f.result()
                assert isinstance(result, dict)


# =============================================================================
# 5. Live Reverse Tunnel Integration: Multi-Worker Mesh Handshake & Keepalive
# =============================================================================


class TestLiveReverseTunnelMeshIntegration:
    """Live integration testing of multi-worker reverse tunnels over /ws/runtime."""

    @pytest.fixture
    def server_client(self):
        config = ServerConfig(host="127.0.0.1", port=8000)
        app = create_app(config)
        with TestClient(app) as client:
            yield client

    def test_live_multi_worker_handshake_and_heartbeat_pulse(self, server_client):
        """
        Simulate 2 edge workers connecting over live WebSockets to /ws/runtime:
        - Worker A: connects with 'llama3:latest'
        - Worker B: connects with 'qwen2.5:coder'
        - Complete 5-step handshake for both.
        - Verify /healthz reports 2 connected workers.
        - Pulse heartbeats on both reverse tunnels.
        - Disconnect Worker A and verify /healthz updates to 1 worker.
        """
        # Worker A Handshake
        with server_client.websocket_connect("/ws/runtime") as ws_a:
            # 1. HELLO
            hello_a = ProtocolEnvelope(
                version="1.0",
                type=FrameType.HELLO,
                message_id="msg_ha",
                sequence=0,
                payload=HelloPayload(runtime_id="rt_node_a", version="1.0.0").model_dump(),
            )
            ws_a.send_text(hello_a.to_json())

            # 2. WELCOME
            welcome_a = ProtocolEnvelope.from_json(ws_a.receive_text())
            assert welcome_a.type == FrameType.WELCOME
            assert welcome_a.sequence == 0
            sess_id_a = welcome_a.payload["session_id"]

            # 3. REGISTER
            reg_a = ProtocolEnvelope(
                version="1.0",
                type=FrameType.REGISTER,
                message_id="msg_ra",
                sequence=1,
                payload=RegisterPayload(
                    runtime_name="node-a",
                    hardware=HardwareSpecs(gpu_name="RTX 4090"),
                    models=[ModelInfo(id="llama3:latest", name="llama3:latest", status="ready")],
                    supported_models=["llama3:latest"],
                ).model_dump(),
            )
            ws_a.send_text(reg_a.to_json())

            # 4. REGISTER_ACK
            ack_a = ProtocolEnvelope.from_json(ws_a.receive_text())
            assert ack_a.type == FrameType.REGISTER_ACK
            assert ack_a.sequence == 1

            # 5. SESSION_READY
            ready_a = ProtocolEnvelope.from_json(ws_a.receive_text())
            assert ready_a.type == FrameType.SESSION_READY
            assert ready_a.sequence == 2
            assert ready_a.payload["api_key"].startswith("vnt_tmp_")

            # Worker B Handshake (nested in separate connection)
            with server_client.websocket_connect("/ws/runtime") as ws_b:
                # 1. HELLO
                hello_b = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.HELLO,
                    message_id="msg_hb",
                    sequence=0,
                    payload=HelloPayload(runtime_id="rt_node_b", version="1.0.0").model_dump(),
                )
                ws_b.send_text(hello_b.to_json())

                # 2. WELCOME
                welcome_b = ProtocolEnvelope.from_json(ws_b.receive_text())
                assert welcome_b.type == FrameType.WELCOME
                assert welcome_b.sequence == 0

                # 3. REGISTER
                reg_b = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.REGISTER,
                    message_id="msg_rb",
                    sequence=1,
                    payload=RegisterPayload(
                        runtime_name="node-b",
                        hardware=HardwareSpecs(gpu_name="A100"),
                        models=[
                            ModelInfo(id="qwen2.5:coder", name="qwen2.5:coder", status="ready")
                        ],
                        supported_models=["qwen2.5:coder"],
                    ).model_dump(),
                )
                ws_b.send_text(reg_b.to_json())

                # 4. REGISTER_ACK
                ack_b = ProtocolEnvelope.from_json(ws_b.receive_text())
                assert ack_b.type == FrameType.REGISTER_ACK

                # 5. SESSION_READY
                ready_b = ProtocolEnvelope.from_json(ws_b.receive_text())
                assert ready_b.type == FrameType.SESSION_READY

                # Verify /healthz sees both workers!
                res_health = server_client.get("/healthz")
                assert res_health.status_code == 200
                data_health = res_health.json()
                assert data_health["workers_connected"] == 2
                assert data_health["models_available"] == ["llama3:latest", "qwen2.5:coder"]

                # Pulse HEARTBEAT from Worker A
                hb_a = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.HEARTBEAT,
                    message_id="msg_hba",
                    sequence=2,  # seq 0 was HELLO, seq 1 was REGISTER
                    session_id=sess_id_a,
                    payload=HeartbeatPayload(active_jobs=1, metrics={"vram": 4096}).model_dump(),
                )
                ws_a.send_text(hb_a.to_json())

                # Receive HEARTBEAT_ACK
                hb_ack_a = ProtocolEnvelope.from_json(ws_a.receive_text())
                assert hb_ack_a.type == FrameType.HEARTBEAT_ACK
                assert (
                    hb_ack_a.sequence == 3
                )  # outgoing seq: 0=WELCOME, 1=REG_ACK, 2=SESS_READY, 3=HB_ACK

            # Worker B connection closed here upon exiting with ws_b
            res_after_b = server_client.get("/healthz")
            assert res_after_b.status_code == 200
            assert res_after_b.json()["workers_connected"] == 1
            assert res_after_b.json()["models_available"] == ["llama3:latest"]

        # Worker A connection closed here upon exiting with ws_a
        res_after_a = server_client.get("/healthz")
        assert res_after_a.status_code == 200
        assert res_after_a.json()["workers_connected"] == 0
        assert res_after_a.json()["models_available"] == []


# =============================================================================
# 6. Advanced Adversarial Stress Scenarios & Boundary Hardening
# =============================================================================


class TestAdditionalAdversarialScenarios:
    """Advanced adversarial challenge testing boundary conditions and failure modes."""

    @pytest.mark.asyncio
    async def test_concurrent_reaper_sweeps_race_immunity(self):
        """Simultaneous reaper sweeps on the same registry must not cause double-evictions or errors."""
        registry = WorkerRegistry(heartbeat_timeout_seconds=45.0)
        now = time.time()

        for i in range(20):
            # 10 expired, 10 fresh
            last_hb = (now - 50.0) if i < 10 else (now - 5.0)
            sess = make_dummy_session(f"s_race_{i}", f"rt_race_{i}", last_heartbeat=last_hb)
            await registry.register_session(sess)

        assert registry.get_worker_count() == 20

        # Launch 5 concurrent reaper sweeps
        results = await asyncio.gather(*(registry.reap_expired_sessions(now=now) for _ in range(5)))

        # Total unique sessions evicted across all sweeps must be exactly 10
        all_evicted_ids = set()
        for res in results:
            for s in res:
                all_evicted_ids.add(s.session_id)

        assert len(all_evicted_ids) == 10
        assert registry.get_worker_count() == 10

    @pytest.mark.asyncio
    async def test_unhandled_exception_in_eviction_callback_does_not_break_reaper(self):
        """If a user-supplied on_session_evicted callback crashes, the registry cleans up safely."""

        def faulty_callback(session: WorkerSession):
            raise RuntimeError("Critical crash inside user callback!")

        registry = WorkerRegistry(
            heartbeat_timeout_seconds=45.0,
            on_session_evicted=faulty_callback,
        )
        now = time.time()
        sess = make_dummy_session("s_faulty", "rt_faulty", last_heartbeat=now - 60.0)
        await registry.register_session(sess)

        # Eviction must succeed despite callback raising
        evicted = await registry.reap_expired_sessions(now=now)
        assert len(evicted) == 1
        assert evicted[0].session_id == "s_faulty"
        assert registry.get_session("s_faulty") is None

    @pytest.mark.asyncio
    async def test_model_names_with_slashes_and_special_characters(self):
        """Model IDs like 'meta-llama/Llama-3-70B-Instruct:q4_k_m' must be handled without regex/parsing bugs."""
        registry = WorkerRegistry()
        dispatcher = RequestDispatcher(registry=registry)

        complex_model = "meta-llama/Llama-3-70B-Instruct:q4_k_m"
        sess = make_dummy_session("s_complex", "rt_complex", models=[complex_model])
        await registry.register_session(sess)

        assert registry.get_available_models() == [complex_model]
        assert dispatcher.select_worker_for_model(complex_model).session_id == "s_complex"

    def test_live_reverse_tunnel_sequence_gap_triggers_protocol_violation(self):
        """Live reverse tunnel must drop connection with protocol violation if worker skips sequence numbers."""
        config = ServerConfig(host="127.0.0.1", port=8000)
        app = create_app(config)

        with TestClient(app) as client:
            with client.websocket_connect("/ws/runtime") as ws:
                # 1. HELLO (seq 0)
                hello = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.HELLO,
                    message_id="msg_h",
                    sequence=0,
                    payload=HelloPayload(runtime_id="rt_gap", version="1.0.0").model_dump(),
                )
                ws.send_text(hello.to_json())

                # Receive WELCOME (seq 0)
                welcome = ProtocolEnvelope.from_json(ws.receive_text())
                assert welcome.type == FrameType.WELCOME

                # 2. Worker maliciously skips sequence 1 and sends REGISTER with sequence 5
                reg_bad = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.REGISTER,
                    message_id="msg_r_bad",
                    sequence=5,  # Sequence gap! Expected 1!
                    payload=RegisterPayload(
                        runtime_name="bad-node",
                        hardware=HardwareSpecs(),
                        models=[],
                        supported_models=["test"],
                    ).model_dump(),
                )
                ws.send_text(reg_bad.to_json())

                # The server MUST close the socket due to sequence gap
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    ws.receive_text()
                assert exc_info.value.code in (4001, 4002)

    def test_live_reverse_tunnel_unauthorized_bootstrap_key_rejected(self):
        """Live reverse tunnel must reject worker sending invalid bootstrap authentication key."""
        config = ServerConfig(
            host="127.0.0.1",
            port=8000,
            bootstrap_key=SecretStr("super_secret_cluster_token"),
        )
        app = create_app(config)

        with TestClient(app) as client:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws/runtime") as ws:
                    # HELLO with wrong auth_key
                    hello = ProtocolEnvelope(
                        version="1.0",
                        type=FrameType.HELLO,
                        message_id="msg_unauth",
                        sequence=0,
                        payload=HelloPayload(
                            runtime_id="rt_unauth",
                            version="1.0.0",
                            auth_key=SecretStr("completely_wrong_key"),
                        ).model_dump(),
                    )
                    ws.send_text(hello.to_json())
                    # Expect connection to be closed immediately
                    ws.receive_text()
            assert exc_info.value.code == 4003
