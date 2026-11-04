"""
Tier 1: Feature Coverage — Server Gateway Core & WebSocket Reverse Tunnel Mesh.

Covers:
- Feature 7: Gateway Module Architecture (viento.server package structure)
- Feature 8: Gateway Configuration (ServerConfig)
- Feature 9: WebSocket Reverse Tunnel Endpoint (/ws/runtime)
- Feature 10: 5-Step Handshake Protocol (HELLO -> WELCOME -> REGISTER -> REGISTER_ACK -> SESSION_READY)
- Feature 11: Wire Protocol Invariants (ProtocolEnvelope, Version 1.0)
- Feature 12: Directional Monotonic Sequence Tracking (sequence 0 on new session)
- Feature 13: Worker Registry & Session State
- Feature 14: Heartbeat Keepalive (HEARTBEAT -> HEARTBEAT_ACK)
- Feature 15: Bootstrap Auth & Ephemeral Key Generation (vnt_tmp_*)
- Feature 16: Health Probes (GET /healthz and GET /readyz)
"""

import time
import uuid

from pydantic import SecretStr

from tests.e2e.conftest import MockEdgeWorker, require_server
from viento.protocol.envelope import (
    FrameType,
    ProtocolEnvelope,
    RegisterAckPayload,
    SessionReadyPayload,
    WelcomePayload,
)


class TestTier1ServerCore:
    """Core server reverse tunnel, handshake, sequence, and health tests."""

    @require_server
    def test_server_package_structure(self):
        """
        Feature 7: Verify viento.server package components exist.
        Authoritative source: PROJECT.md Feature 7 & Code Layout.
        """
        import viento.server
        import viento.server.app
        import viento.server.config
        import viento.server.registry
        import viento.server.router
        import viento.server.streaming

        assert hasattr(viento.server.app, "create_app")
        assert hasattr(viento.server.config, "ServerConfig")

    @require_server
    def test_server_config_defaults(self):
        """
        Feature 8: Verify ServerConfig default values and environment overrides.
        """
        from viento.server.config import ServerConfig

        cfg = ServerConfig()
        assert cfg.host in ["0.0.0.0", "127.0.0.1"]
        assert cfg.port == 8000
        assert cfg.worker_timeout == 45
        assert cfg.job_timeout == 120

    def test_mock_worker_handshake_flow(self, mock_worker):
        """
        Feature 10: Validate canonical 5-step handshake sequence.
        HELLO -> WELCOME -> REGISTER -> REGISTER_ACK -> SESSION_READY.
        Authoritative source: spec_miner_survey_2 & PROJECT.md Feature 10.
        """
        # Step 1: Worker emits HELLO
        hello_env = mock_worker.create_hello_envelope()
        assert hello_env.type == FrameType.HELLO
        assert hello_env.sequence == 0
        assert hello_env.payload["version"] == "1.0.0"

        # Step 2: Gateway emits WELCOME (sequence must be 0 for new session)
        session_id = f"vnt_sess_{uuid.uuid4().hex[:12]}"
        welcome_payload = WelcomePayload(
            session_id=session_id,
            status="connected",
            assigned_at=time.time(),
            heartbeat_interval=15.0,
        )
        welcome_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.WELCOME,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=0,
            timestamp=time.time(),
            session_id=session_id,
            payload=welcome_payload.model_dump(),
        )
        mock_worker.handle_welcome(welcome_env)
        assert mock_worker.session_id == session_id
        assert mock_worker.status == "welcomed"

        # Step 3: Worker emits REGISTER
        reg_env = mock_worker.create_register_envelope()
        assert reg_env.type == FrameType.REGISTER
        assert reg_env.sequence == 1
        assert "llama3:latest" in reg_env.payload["supported_models"]

        # Step 4: Gateway emits REGISTER_ACK
        reg_ack_payload = RegisterAckPayload(
            status="registered",
            registered_models=mock_worker.models,
        )
        reg_ack_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.REGISTER_ACK,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=1,
            timestamp=time.time(),
            session_id=session_id,
            payload=reg_ack_payload.model_dump(),
        )
        mock_worker.handle_register_ack(reg_ack_env)
        assert mock_worker.status == "registered"

        # Step 5: Gateway emits SESSION_READY with ephemeral API key
        session_ready_payload = SessionReadyPayload(
            session_id=session_id,
            api_key=SecretStr(f"vnt_tmp_{uuid.uuid4().hex}"),
            expires_at=time.time() + 3600,
            ttl_seconds=3600,
        )
        session_ready_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.SESSION_READY,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=2,
            timestamp=time.time(),
            session_id=session_id,
            payload=session_ready_payload.model_dump(),
        )
        mock_worker.handle_session_ready(session_ready_env)
        assert mock_worker.status == "ready"
        assert mock_worker.api_key.startswith("vnt_tmp_")

    def test_heartbeat_keepalive_exchange(self, mock_worker):
        """
        Feature 14: Verify periodic HEARTBEAT and HEARTBEAT_ACK sequence.
        """
        mock_worker.session_id = "test_sess_01"
        hb_env = mock_worker.create_heartbeat_envelope()
        assert hb_env.type == FrameType.HEARTBEAT
        assert "active_jobs" in hb_env.payload
        assert "metrics" in hb_env.payload

        hb_ack_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.HEARTBEAT_ACK,
            message_id="msg_ack_01",
            sequence=0,
            timestamp=time.time(),
            session_id=mock_worker.session_id,
            payload={"timestamp": time.time()},
        )
        mock_worker.handle_heartbeat_ack(hb_ack_env)
        assert mock_worker.expected_incoming_sequence == 1

    @require_server
    def test_health_probes_endpoints(self, server_app):
        """
        Feature 16: Verify GET /healthz and GET /readyz endpoints.
        """
        from starlette.testclient import TestClient

        client = TestClient(server_app)

        # Healthz probe
        res_health = client.get("/healthz")
        assert res_health.status_code == 200
        data = res_health.json()
        assert data.get("status") in ["healthy", "ok"]
        assert "workers_connected" in data or "nodes_connected" in data

        # Readyz probe
        res_ready = client.get("/readyz")
        assert res_ready.status_code in [200, 503]

    @require_server
    def test_ws_reverse_tunnel_live_handshake(self, server_app):
        """
        Features 9, 10, 12, 15: Live WebSocket reverse tunnel handshake against /ws/runtime.
        """
        from starlette.testclient import TestClient

        client = TestClient(server_app)
        worker = MockEdgeWorker(node_name="live-test-node", models=["llama3:latest"])

        with client.websocket_connect("/ws/runtime") as ws:
            # 1. Send HELLO
            hello = worker.create_hello_envelope()
            ws.send_text(hello.to_json())

            # 2. Receive WELCOME
            welcome_raw = ws.receive_text()
            welcome = ProtocolEnvelope.from_json(welcome_raw)
            assert welcome.type == FrameType.WELCOME
            assert welcome.sequence == 0
            worker.handle_welcome(welcome)

            # 3. Send REGISTER
            register = worker.create_register_envelope()
            ws.send_text(register.to_json())

            # 4. Receive REGISTER_ACK
            ack_raw = ws.receive_text()
            ack = ProtocolEnvelope.from_json(ack_raw)
            assert ack.type == FrameType.REGISTER_ACK
            worker.handle_register_ack(ack)

            # 5. Receive SESSION_READY
            ready_raw = ws.receive_text()
            ready = ProtocolEnvelope.from_json(ready_raw)
            assert ready.type == FrameType.SESSION_READY
            worker.handle_session_ready(ready)
            assert worker.api_key.startswith("vnt_tmp_")
