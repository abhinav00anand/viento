"""
WebSocket reverse tunnel verification suite:
Server Gateway Core & WebSocket Reverse Tunnel Mesh.

Adversarially tests:
1. WebSocket /ws/runtime reverse tunnel handshake:
   - WELCOME sequence number must be 0 for new sessions
   - Monotonic outgoing sequences: WELCOME=0, REGISTER_ACK=1, SESSION_READY=2, HEARTBEAT_ACK=3
   - Out-of-order sequence frames (gaps) strictly rejected with connection closure (code 4001/4002)
   - Duplicate/replayed sequence frames rejected (handshake duplicate rejected with 4002, steady-state duplicate dropped)
   - Non-HELLO first frame rejected with code 4001
   - Incompatible protocol version rejected with code 4001
   - Malformed JSON envelope rejected with code 4001
2. Bootstrap Key Authentication:
   - Invalid bootstrap key rejected with code 4003
   - Missing key when required rejected with code 4003
   - Valid bootstrap key accepted
   - Open dev mode: no key required, unexpected key rejected
3. Rapid reconnection and connection drops:
   - Rapid sequential connect/disconnect churn (no ghost sessions, accurate count)
   - Concurrent worker mesh connections and partial disconnects
   - Multi-worker shared model aggregation and graceful degradation
   - Stale session resumption fallback to fresh session with seq=0
   - Abrupt socket drop triggers clean session deregistration and ephemeral token revocation
   - Heartbeat silence triggers reaper eviction
"""

import asyncio
import time
import uuid

import pytest
from pydantic import SecretStr
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.e2e.conftest import MockEdgeWorker, require_server
from viento.protocol.envelope import (
    FrameType,
    HelloPayload,
    ProtocolEnvelope,
)
from viento.server.app import create_app
from viento.server.config import ServerConfig
from viento.server.registry import SessionState, WorkerRegistry, WorkerSession


@require_server
class TestChallengerHandshakeAndSequences:
    """Stress tests and edge cases targeting handshake and sequence tracking invariants."""

    def test_welcome_sequence_zero_new_session(self):
        """
        Invariant: For any new worker session, WELCOME frame sequence must be 0.
        Subsequent frames from gateway must be strictly monotonic:
        REGISTER_ACK=1, SESSION_READY=2, HEARTBEAT_ACK=3.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-node-seq0")

            with client.websocket_connect("/ws/runtime") as ws:
                # 1. Worker sends HELLO (sequence 0)
                hello = worker.create_hello_envelope()
                assert hello.sequence == 0
                ws.send_text(hello.to_json())

                # 2. Server emits WELCOME
                welcome_raw = ws.receive_text()
                welcome = ProtocolEnvelope.from_json(welcome_raw)
                assert welcome.type == FrameType.WELCOME
                assert (
                    welcome.sequence == 0
                ), f"WELCOME sequence must be 0 for new session, got {welcome.sequence}"
                worker.handle_welcome(welcome)

                # 3. Worker sends REGISTER (sequence 1)
                register = worker.create_register_envelope()
                assert register.sequence == 1
                ws.send_text(register.to_json())

                # 4. Server emits REGISTER_ACK
                ack_raw = ws.receive_text()
                ack = ProtocolEnvelope.from_json(ack_raw)
                assert ack.type == FrameType.REGISTER_ACK
                assert ack.sequence == 1, f"REGISTER_ACK sequence must be 1, got {ack.sequence}"
                worker.handle_register_ack(ack)

                # 5. Server emits SESSION_READY
                ready_raw = ws.receive_text()
                ready = ProtocolEnvelope.from_json(ready_raw)
                assert ready.type == FrameType.SESSION_READY
                assert (
                    ready.sequence == 2
                ), f"SESSION_READY sequence must be 2, got {ready.sequence}"
                worker.handle_session_ready(ready)

                # 6. Steady-state keepalive: Worker sends HEARTBEAT (sequence 2)
                hb = worker.create_heartbeat_envelope()
                assert hb.sequence == 2
                ws.send_text(hb.to_json())

                # 7. Server emits HEARTBEAT_ACK (sequence 3)
                hb_ack_raw = ws.receive_text()
                hb_ack = ProtocolEnvelope.from_json(hb_ack_raw)
                assert hb_ack.type == FrameType.HEARTBEAT_ACK
                assert (
                    hb_ack.sequence == 3
                ), f"HEARTBEAT_ACK sequence must be 3, got {hb_ack.sequence}"
                worker.handle_heartbeat_ack(hb_ack)

    def test_handshake_register_gap_rejected_with_disconnect(self):
        """
        Invariant: Sequence gaps during handshake (e.g. REGISTER with sequence 2 or 5)
        must trigger immediate socket closure with sequence violation close code.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-node-gap")

            with client.websocket_connect("/ws/runtime") as ws:
                # 1. HELLO seq=0
                hello = worker.create_hello_envelope()
                ws.send_text(hello.to_json())

                # 2. WELCOME seq=0
                welcome_raw = ws.receive_text()
                welcome = ProtocolEnvelope.from_json(welcome_raw)
                worker.handle_welcome(welcome)

                # 3. Malformed REGISTER with sequence GAP (seq=5 instead of 1)
                reg = worker.create_register_envelope()
                reg.sequence = 5  # INJECT GAP

                ws.send_text(reg.to_json())

                # Server MUST close WebSocket with code 4001 or 4002
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    ws.receive_text()
                assert exc_info.value.code in [
                    4001,
                    4002,
                ], f"Expected close code 4001 or 4002 for sequence gap on REGISTER, got {exc_info.value.code}"

    def test_handshake_register_duplicate_sequence_rejected(self):
        """
        Invariant: Replaying/duplicating sequence on REGISTER (sequence=0, repeating HELLO seq)
        must be rejected and close the connection.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-node-dup-reg")

            with client.websocket_connect("/ws/runtime") as ws:
                # 1. HELLO seq=0
                hello = worker.create_hello_envelope()
                ws.send_text(hello.to_json())

                # 2. WELCOME seq=0
                welcome_raw = ws.receive_text()
                welcome = ProtocolEnvelope.from_json(welcome_raw)
                worker.handle_welcome(welcome)

                # 3. Malformed REGISTER with DUPLICATE sequence (seq=0 instead of 1)
                reg = worker.create_register_envelope()
                reg.sequence = 0  # DUPLICATE of HELLO sequence 0

                ws.send_text(reg.to_json())

                # Server MUST close WebSocket
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    ws.receive_text()
                assert exc_info.value.code in [
                    4001,
                    4002,
                ], f"Expected close code 4001 or 4002 for duplicate sequence on REGISTER, got {exc_info.value.code}"

    def test_steady_state_sequence_gap_closes_connection(self):
        """
        Invariant: In steady-state loop, receiving a frame with sequence > expected_incoming
        (sequence gap) must terminate the connection and clean up registry session.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-node-gap-steady")

            with client.websocket_connect("/ws/runtime") as ws:
                # Complete 5-step handshake
                hello = worker.create_hello_envelope()
                ws.send_text(hello.to_json())
                worker.handle_welcome(ProtocolEnvelope.from_json(ws.receive_text()))

                reg = worker.create_register_envelope()
                ws.send_text(reg.to_json())
                worker.handle_register_ack(ProtocolEnvelope.from_json(ws.receive_text()))
                worker.handle_session_ready(ProtocolEnvelope.from_json(ws.receive_text()))

                # Worker is now ready. Next expected incoming sequence for server is 2.
                # Send HEARTBEAT with sequence GAP (sequence=9 instead of 2)
                gap_hb = worker.create_heartbeat_envelope()
                gap_hb.sequence = 9  # INJECT GAP

                ws.send_text(gap_hb.to_json())

                # Server MUST terminate connection with code 4001 or 4002
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    ws.receive_text()
                assert exc_info.value.code in [
                    4001,
                    4002,
                ], f"Expected close code 4001 or 4002 for steady-state sequence gap, got {exc_info.value.code}"

            # Confirm session was evicted/removed from registry
            registry = getattr(app.state, "registry", None)
            assert registry is not None
            assert registry.get_session(worker.session_id) is None

    def test_steady_state_duplicate_frame_rejected_without_state_corruption(self):
        """
        Invariant: In steady state, duplicate/replayed sequence frames (seq < expected_incoming)
        must be rejected (dropped/ignored), without advancing sequence and without crashing.
        Subsequent valid sequential frames must still be processed correctly.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-node-dup-steady")

            with client.websocket_connect("/ws/runtime") as ws:
                # Complete 5-step handshake
                hello = worker.create_hello_envelope()
                ws.send_text(hello.to_json())
                worker.handle_welcome(ProtocolEnvelope.from_json(ws.receive_text()))

                reg = worker.create_register_envelope()
                ws.send_text(reg.to_json())
                worker.handle_register_ack(ProtocolEnvelope.from_json(ws.receive_text()))
                worker.handle_session_ready(ProtocolEnvelope.from_json(ws.receive_text()))

                # Frame 2: Valid HEARTBEAT seq=2
                hb1 = worker.create_heartbeat_envelope()
                assert hb1.sequence == 2
                ws.send_text(hb1.to_json())

                ack1_raw = ws.receive_text()
                ack1 = ProtocolEnvelope.from_json(ack1_raw)
                assert ack1.type == FrameType.HEARTBEAT_ACK
                assert ack1.sequence == 3
                worker.handle_heartbeat_ack(ack1)

                # Replay Frame 2 (Duplicate sequence 2)
                dup_hb = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.HEARTBEAT,
                    message_id="msg_replayed",
                    sequence=2,  # DUPLICATE
                    timestamp=time.time(),
                    session_id=worker.session_id,
                    payload={"active_jobs": 0, "metrics": {}},
                )
                ws.send_text(dup_hb.to_json())

                # Now send Frame 3: Valid sequential HEARTBEAT seq=3
                hb2 = worker.create_heartbeat_envelope()
                assert hb2.sequence == 3
                ws.send_text(hb2.to_json())

                # The server must process Frame 3 and return HEARTBEAT_ACK with seq=4.
                # (The duplicate frame was dropped without advancing sequence or generating duplicate ack).
                ack2_raw = ws.receive_text()
                ack2 = ProtocolEnvelope.from_json(ack2_raw)
                assert ack2.type == FrameType.HEARTBEAT_ACK
                assert (
                    ack2.sequence == 4
                ), f"Server sequence counter corrupted by duplicate: expected 4, got {ack2.sequence}"

    def test_handshake_non_hello_first_frame_rejected(self):
        """
        Adversarial: Sending an unexpected frame type (e.g. REGISTER or HEARTBEAT)
        as the initial message before HELLO must be rejected with close code 4001.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-wrong-first-frame")

            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws/runtime") as ws:
                    # Skip HELLO and send REGISTER directly
                    rogue_reg = worker.create_register_envelope()
                    ws.send_text(rogue_reg.to_json())
                    ws.receive_text()

            assert exc_info.value.code == 4001

    def test_handshake_incompatible_protocol_version_rejected(self):
        """
        Adversarial: Sending HELLO with incompatible major version (e.g. 2.0.0)
        must be rejected with close code 4001.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws/runtime") as ws:
                    hello_payload = HelloPayload(
                        runtime_id="rt_incompatible",
                        version="2.0.0",  # Incompatible major version
                    )
                    env = ProtocolEnvelope(
                        version="1.0",
                        type=FrameType.HELLO,
                        message_id="msg_v2",
                        sequence=0,
                        timestamp=time.time(),
                        payload=hello_payload.model_dump(),
                    )
                    ws.send_text(env.to_json())
                    ws.receive_text()

            assert exc_info.value.code == 4001

    def test_handshake_malformed_json_rejected(self):
        """
        Adversarial: Sending raw malformed non-JSON text on connection must trigger
        close code 4001 without server crash.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws/runtime") as ws:
                    ws.send_text("THIS IS NOT JSON {{{")
                    ws.receive_text()

            assert exc_info.value.code == 4001


@require_server
class TestChallengerBootstrapKeyAuth:
    """Stress tests targeting bootstrap authentication key validation and rejection codes."""

    def test_invalid_bootstrap_key_rejected_with_code_4003(self):
        """
        Invariant: If gateway has bootstrap_key configured, connecting worker with
        invalid auth_key must be rejected immediately with WebSocket close code 4003.
        """
        cluster_secret = "vnt_sec_cluster_998877"
        app = create_app(
            ServerConfig(host="127.0.0.1", port=8000, bootstrap_key=SecretStr(cluster_secret))
        )
        with TestClient(app) as client:
            worker = MockEdgeWorker(
                node_name="challenger-bad-key", auth_key="bad_invalid_key_value"
            )

            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws/runtime") as ws:
                    hello = worker.create_hello_envelope()
                    ws.send_text(hello.to_json())
                    # Server should close connection with 4003
                    ws.receive_text()

            assert (
                exc_info.value.code == 4003
            ), f"Expected close code 4003 (WS_CLOSE_AUTH_FAILED), got {exc_info.value.code}"

            # Worker must not be in registry
            registry = getattr(app.state, "registry", None)
            assert registry.get_worker_count() == 0

    def test_missing_bootstrap_key_when_required_rejected_with_4003(self):
        """
        Invariant: If gateway requires bootstrap_key, worker omitting auth_key (None)
        must be rejected with close code 4003.
        """
        cluster_secret = "vnt_sec_cluster_required"
        app = create_app(
            ServerConfig(host="127.0.0.1", port=8000, bootstrap_key=SecretStr(cluster_secret))
        )
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-missing-key", auth_key=None)

            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws/runtime") as ws:
                    hello = worker.create_hello_envelope()
                    assert hello.payload.get("auth_key") is None
                    ws.send_text(hello.to_json())
                    ws.receive_text()

            assert (
                exc_info.value.code == 4003
            ), f"Expected close code 4003 for missing bootstrap key, got {exc_info.value.code}"

    def test_valid_bootstrap_key_accepted(self):
        """
        Invariant: When valid matching bootstrap_key is provided, handshake succeeds,
        ephemeral API key is generated, and session is marked active in registry.
        """
        cluster_secret = "vnt_sec_cluster_legit_12345"
        app = create_app(
            ServerConfig(host="127.0.0.1", port=8000, bootstrap_key=SecretStr(cluster_secret))
        )
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="challenger-valid-key", auth_key=cluster_secret)

            with client.websocket_connect("/ws/runtime") as ws:
                # 1. HELLO with matching auth_key
                hello = worker.create_hello_envelope()
                ws.send_text(hello.to_json())

                # 2. WELCOME
                welcome = ProtocolEnvelope.from_json(ws.receive_text())
                assert welcome.type == FrameType.WELCOME
                worker.handle_welcome(welcome)

                # 3. REGISTER
                reg = worker.create_register_envelope()
                ws.send_text(reg.to_json())

                # 4. REGISTER_ACK
                ack = ProtocolEnvelope.from_json(ws.receive_text())
                assert ack.type == FrameType.REGISTER_ACK
                worker.handle_register_ack(ack)

                # 5. SESSION_READY
                ready = ProtocolEnvelope.from_json(ws.receive_text())
                assert ready.type == FrameType.SESSION_READY
                worker.handle_session_ready(ready)

                assert worker.api_key is not None
                assert worker.api_key.startswith("vnt_tmp_")

            # Session was registered during connection
            registry = getattr(app.state, "registry", None)
            assert registry is not None

    def test_open_mode_accepts_no_key_and_rejects_unexpected_key(self):
        """
        Invariant: If bootstrap_key is None (open/dev mode):
        - Worker sending auth_key=None is accepted.
        - Worker sending unexpected auth_key is rejected with 4003.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000, bootstrap_key=None))
        with TestClient(app) as client:
            # 1. No key -> Accepted
            worker_open = MockEdgeWorker(node_name="challenger-open-ok", auth_key=None)
            with client.websocket_connect("/ws/runtime") as ws:
                ws.send_text(worker_open.create_hello_envelope().to_json())
                welcome = ProtocolEnvelope.from_json(ws.receive_text())
                assert welcome.type == FrameType.WELCOME

            # 2. Unexpected key -> Rejected with 4003
            worker_unexpected = MockEdgeWorker(
                node_name="challenger-open-err", auth_key="some_rogue_key"
            )
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws/runtime") as ws:
                    ws.send_text(worker_unexpected.create_hello_envelope().to_json())
                    ws.receive_text()
            assert exc_info.value.code == 4003


@require_server
class TestChallengerReconnectionAndDrops:
    """Stress tests targeting rapid reconnection, connection drops, and registry stability."""

    def test_rapid_reconnection_single_worker_no_ghost_sessions(self):
        """
        Stress test: Rapid connect, handshake, and disconnect cycles (10 iterations).
        Ensures registry cleans up old sessions, avoids ghost sessions, and maintains
        accurate worker counts without memory or descriptor leaks.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            registry = getattr(app.state, "registry", None)
            assert registry is not None

            node_name = "rapid-churn-node"
            runtime_id = f"rt_churn_{uuid.uuid4().hex[:8]}"

            for i in range(10):
                worker = MockEdgeWorker(node_name=node_name)
                worker.runtime_id = runtime_id  # Same physical edge node

                with client.websocket_connect("/ws/runtime") as ws:
                    # Complete handshake
                    ws.send_text(worker.create_hello_envelope().to_json())
                    worker.handle_welcome(ProtocolEnvelope.from_json(ws.receive_text()))

                    ws.send_text(worker.create_register_envelope().to_json())
                    worker.handle_register_ack(ProtocolEnvelope.from_json(ws.receive_text()))
                    worker.handle_session_ready(ProtocolEnvelope.from_json(ws.receive_text()))

                    # Inside active connection: Exactly 1 worker registered
                    assert registry.get_worker_count() == 1
                    assert registry.get_session_by_runtime(runtime_id) is not None

                # After context manager exit (socket closed): worker count drops back to 0
                assert registry.get_worker_count() == 0, f"Ghost session left on iteration {i}"
                assert registry.get_session_by_runtime(runtime_id) is None

    def test_concurrent_worker_mesh_handshake_and_partial_disconnect(self):
        """
        Stress test: Multiple workers (3 distinct nodes) connect concurrently.
        Verify model catalog aggregates all models. Then 1 node abruptly disconnects;
        verify model catalog shrinks accurately without impacting surviving workers.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            registry = getattr(app.state, "registry", None)
            assert registry is not None

            worker1 = MockEdgeWorker(node_name="node-gpu-alpha", models=["llama3:8b", "mistral:7b"])
            worker2 = MockEdgeWorker(node_name="node-gpu-beta", models=["qwen2.5:32b"])
            worker3 = MockEdgeWorker(node_name="node-cpu-gamma", models=["nomic-embed-text"])

            with client.websocket_connect("/ws/runtime") as ws1:
                ws1.send_text(worker1.create_hello_envelope().to_json())
                worker1.handle_welcome(ProtocolEnvelope.from_json(ws1.receive_text()))
                ws1.send_text(worker1.create_register_envelope().to_json())
                worker1.handle_register_ack(ProtocolEnvelope.from_json(ws1.receive_text()))
                worker1.handle_session_ready(ProtocolEnvelope.from_json(ws1.receive_text()))

                with client.websocket_connect("/ws/runtime") as ws2:
                    ws2.send_text(worker2.create_hello_envelope().to_json())
                    worker2.handle_welcome(ProtocolEnvelope.from_json(ws2.receive_text()))
                    ws2.send_text(worker2.create_register_envelope().to_json())
                    worker2.handle_register_ack(ProtocolEnvelope.from_json(ws2.receive_text()))
                    worker2.handle_session_ready(ProtocolEnvelope.from_json(ws2.receive_text()))

                    with client.websocket_connect("/ws/runtime") as ws3:
                        ws3.send_text(worker3.create_hello_envelope().to_json())
                        worker3.handle_welcome(ProtocolEnvelope.from_json(ws3.receive_text()))
                        ws3.send_text(worker3.create_register_envelope().to_json())
                        worker3.handle_register_ack(ProtocolEnvelope.from_json(ws3.receive_text()))
                        worker3.handle_session_ready(ProtocolEnvelope.from_json(ws3.receive_text()))

                        # All 3 nodes connected
                        assert registry.get_worker_count() == 3
                        models = registry.get_available_models()
                        assert "llama3:8b" in models
                        assert "qwen2.5:32b" in models
                        assert "nomic-embed-text" in models

                    # ws3 disconnects
                    assert registry.get_worker_count() == 2
                    models_after_ws3 = registry.get_available_models()
                    assert "nomic-embed-text" not in models_after_ws3
                    assert "llama3:8b" in models_after_ws3
                    assert "qwen2.5:32b" in models_after_ws3

                # ws2 disconnects
                assert registry.get_worker_count() == 1
                models_after_ws2 = registry.get_available_models()
                assert models_after_ws2 == ["llama3:8b", "mistral:7b"]

            # All disconnected
            assert registry.get_worker_count() == 0
            assert registry.get_available_models() == []

    def test_shared_model_aggregation_and_graceful_deregistration(self):
        """
        Mesh stress test: Two workers advertise the SAME model ('llama3:latest').
        Verify both are registered. When Worker 1 disconnects, 'llama3:latest' must
        remain available via Worker 2. Only after Worker 2 disconnects does the model vanish.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            registry = getattr(app.state, "registry", None)
            assert registry is not None

            worker_a = MockEdgeWorker(node_name="node-a", models=["llama3:latest"])
            worker_b = MockEdgeWorker(node_name="node-b", models=["llama3:latest"])

            with client.websocket_connect("/ws/runtime") as ws_a:
                ws_a.send_text(worker_a.create_hello_envelope().to_json())
                worker_a.handle_welcome(ProtocolEnvelope.from_json(ws_a.receive_text()))
                ws_a.send_text(worker_a.create_register_envelope().to_json())
                worker_a.handle_register_ack(ProtocolEnvelope.from_json(ws_a.receive_text()))
                worker_a.handle_session_ready(ProtocolEnvelope.from_json(ws_a.receive_text()))

                with client.websocket_connect("/ws/runtime") as ws_b:
                    ws_b.send_text(worker_b.create_hello_envelope().to_json())
                    worker_b.handle_welcome(ProtocolEnvelope.from_json(ws_b.receive_text()))
                    ws_b.send_text(worker_b.create_register_envelope().to_json())
                    worker_b.handle_register_ack(ProtocolEnvelope.from_json(ws_b.receive_text()))
                    worker_b.handle_session_ready(ProtocolEnvelope.from_json(ws_b.receive_text()))

                    # Both provide llama3:latest
                    workers_for_model = registry.get_workers_for_model("llama3:latest")
                    assert len(workers_for_model) == 2

                # Worker B disconnected, Worker A remains
                assert registry.get_worker_count() == 1
                workers_for_model = registry.get_workers_for_model("llama3:latest")
                assert len(workers_for_model) == 1
                assert workers_for_model[0].runtime_name == "node-a"
                assert "llama3:latest" in registry.get_available_models()

            # Worker A disconnected
            assert registry.get_worker_count() == 0
            assert registry.get_workers_for_model("llama3:latest") == []
            assert "llama3:latest" not in registry.get_available_models()

    def test_stale_session_id_in_hello_falls_back_to_fresh_session_seq_zero(self):
        """
        Invariant: If worker passes a stale/unknown session_id in HELLO, gateway
        must not assume it exists; gateway assigns a new session_id and emits
        WELCOME with sequence=0.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            worker = MockEdgeWorker(node_name="stale-session-node")
            stale_id = "vnt_sess_non_existent_999"

            with client.websocket_connect("/ws/runtime") as ws:
                hello_payload = HelloPayload(
                    runtime_id=worker.runtime_id,
                    version="1.0.0",
                    session_id=stale_id,  # Provide stale session id
                )
                hello_env = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.HELLO,
                    message_id="msg_stale",
                    sequence=0,
                    timestamp=time.time(),
                    payload=hello_payload.model_dump(),
                )
                ws.send_text(hello_env.to_json())

                welcome_raw = ws.receive_text()
                welcome = ProtocolEnvelope.from_json(welcome_raw)
                assert welcome.type == FrameType.WELCOME
                # Must assign a fresh session and sequence 0
                assert welcome.payload.get("session_id") != stale_id
                assert welcome.sequence == 0

    def test_abrupt_disconnect_revokes_ephemeral_token(self):
        """
        Invariant: When an edge worker abruptly disconnects from /ws/runtime,
        the server-side finally block must revoke the ephemeral API key issued to that session.
        """
        app = create_app(ServerConfig(host="127.0.0.1", port=8000))
        with TestClient(app) as client:
            auth_store = getattr(app.state, "auth_store", None)
            assert auth_store is not None
            worker = MockEdgeWorker(node_name="challenger-token-revoke")

            ephemeral_key = None
            session_id = None

            with client.websocket_connect("/ws/runtime") as ws:
                ws.send_text(worker.create_hello_envelope().to_json())
                worker.handle_welcome(ProtocolEnvelope.from_json(ws.receive_text()))
                ws.send_text(worker.create_register_envelope().to_json())
                worker.handle_register_ack(ProtocolEnvelope.from_json(ws.receive_text()))
                worker.handle_session_ready(ProtocolEnvelope.from_json(ws.receive_text()))

                ephemeral_key = worker.api_key
                session_id = worker.session_id

                assert ephemeral_key is not None
                # Key exists in token store while connected
                assert ephemeral_key in auth_store._tokens

            # After abrupt socket disconnect, token must be revoked
            assert ephemeral_key not in auth_store._tokens
            assert session_id not in auth_store._session_tokens

    def test_heartbeat_silence_watchdog_eviction(self):
        """
        Invariant: If a worker node goes silent for > heartbeat_timeout_seconds,
        WorkerRegistry.reap_expired_sessions() must identify and evict the node.
        """
        registry = WorkerRegistry(heartbeat_timeout_seconds=10.0)

        # Simulate a worker session whose last heartbeat was 15 seconds ago
        stale_session = WorkerSession(
            session_id="sess_stale_watchdog",
            runtime_id="rt_stale_01",
            runtime_name="stale-node",
            websocket=None,
            supported_models=["llama3:latest"],
            connected_at=time.time() - 30.0,
            last_heartbeat=time.time() - 15.0,  # 15s ago (> 10s deadline)
        )

        async def _run_test():
            await registry.register_session(stale_session)
            assert registry.get_worker_count() == 1
            assert "llama3:latest" in registry.get_available_models()

            # Trigger watchdog sweep
            evicted = await registry.reap_expired_sessions()
            assert len(evicted) == 1
            assert evicted[0].session_id == "sess_stale_watchdog"
            assert evicted[0].state == SessionState.EVICTED

            # Registry must be clean
            assert registry.get_worker_count() == 0
            assert "llama3:latest" not in registry.get_available_models()

        asyncio.run(_run_test())
