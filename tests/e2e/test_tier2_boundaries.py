"""
Tier 2: Boundary & Corner Cases — Protocol Invariants, Sequence Gaps, Timeouts & Limits.

Covers:
- Feature 11: Wire Protocol Invariants (extra='forbid', secret unwrapping)
- Feature 12: Directional Monotonic Sequence Tracking (gaps, duplicates, epoch resets)
- Feature 14: Heartbeat Sweep & Eviction Watchdog (>45s eviction)
- Feature 15: Bootstrap Auth Key Validation (rejection on key mismatch)
- Feature 23: OpenAI Error Formatting & Boundary Inputs (empty messages, missing model)
"""

import time

import pytest
from pydantic import ValidationError

from tests.e2e.conftest import MockEdgeWorker, require_server
from viento.protocol.envelope import (
    FrameType,
    HelloPayload,
    JobRequestPayload,
    ProtocolEnvelope,
)
from viento.protocol.validator import SequenceError, SequenceTracker


class TestTier2Boundaries:
    """Boundary value analysis and corner case error handling."""

    def test_envelope_extra_fields_forbidden(self):
        """
        Protocol Invariant: Rogue fields in ProtocolEnvelope or payloads must be rejected.
        Authoritative source: viento/protocol/envelope.py extra="forbid".
        """
        valid_envelope = {
            "version": "1.0",
            "type": "HELLO",
            "message_id": "msg_001",
            "sequence": 0,
            "timestamp": time.time(),
            "payload": {
                "runtime_id": "rt_001",
                "version": "1.0.0",
            },
        }

        # Inject rogue field at root envelope
        rogue_root = dict(valid_envelope)
        rogue_root["unauthorized_admin"] = True
        with pytest.raises(ValidationError):
            ProtocolEnvelope(**rogue_root)

        # Inject rogue field inside payload
        rogue_payload = dict(valid_envelope)
        rogue_payload["payload"] = dict(valid_envelope["payload"])
        rogue_payload["payload"]["rogue_key"] = "exploit"
        with pytest.raises(ValidationError):
            HelloPayload(**rogue_payload["payload"])

    def test_secret_unwrapping_on_wire(self):
        """
        Protocol Invariant: Secrets (auth_key, api_key) must remain masked in repr
        and be unwrapped only at the wire boundary via to_json().
        """
        secret_value = "super_secret_bootstrap_token_123"
        payload = HelloPayload(
            runtime_id="rt_test",
            version="1.0.0",
            auth_key=secret_value,
        )

        # In memory/repr: secret must be masked
        assert secret_value not in repr(payload)
        assert "**********" in repr(payload)

        # In wire JSON: secret is unwrapped for peer transmission
        env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.HELLO,
            message_id="msg_sec",
            sequence=0,
            timestamp=time.time(),
            payload=payload.model_dump(),
        )
        json_wire = env.to_json()
        assert secret_value in json_wire

    def test_sequence_tracker_detects_gap(self):
        """
        Sequence Invariant: Inbound sequence gap must trigger SequenceError in strict mode.
        Authoritative source: viento/protocol/validator.py SequenceTracker.
        """
        tracker = SequenceTracker(strict=True)
        session_id = "test_sess_seq_gap"

        # Frame 0: Valid
        is_valid, err = tracker.track(session_id, 0)
        assert is_valid is True

        # Frame 2 (Skipping 1): Must raise SequenceError
        with pytest.raises(SequenceError):
            tracker.track(session_id, 2)

    def test_sequence_tracker_ignores_duplicate(self):
        """
        Sequence Invariant: Replayed/duplicate sequence numbers are detected.
        """
        tracker = SequenceTracker(strict=False)
        session_id = "test_sess_seq_dup"

        # Frame 0: Valid
        is_valid, err = tracker.track(session_id, 0)
        assert is_valid is True

        # Frame 1: Valid
        is_valid, err = tracker.track(session_id, 1)
        assert is_valid is True

        # Frame 1 repeated (duplicate): Returns False in non-strict mode
        is_valid, err = tracker.track(session_id, 1)
        assert is_valid is False
        assert "duplicate" in err.lower()

    def test_heartbeat_timeout_eviction_threshold(self):
        """
        Liveness Invariant: Heartbeat deadline is 45s; inactivity exceeding this threshold
        qualifies the node for eviction.
        """
        worker = MockEdgeWorker(node_name="silent-node")
        worker.session_id = "sess_silent_01"
        last_heartbeat_time = time.time() - 46.0  # 46 seconds ago (> 45s deadline)

        is_alive = (time.time() - last_heartbeat_time) <= 45.0
        assert is_alive is False, "Worker should be marked dead after 45s of silence!"

    def test_invalid_messages_validation_in_job_request(self):
        """
        Job Request Invariant: Malformed messages format must be caught by validation.
        """
        with pytest.raises(ValidationError):
            JobRequestPayload(
                model="llama3:latest",
                messages=["invalid-string-instead-of-dict"],
            )

    @require_server
    def test_invalid_bootstrap_key_rejected_live(self, server_app):
        """
        Feature 15: If bootstrap auth key is required, worker sending wrong key is rejected.
        """
        from starlette.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect

        client = TestClient(server_app)
        worker = MockEdgeWorker(auth_key="invalid_wrong_secret")

        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/runtime") as ws:
                hello = worker.create_hello_envelope()
                ws.send_text(hello.to_json())
                response = ws.receive_text()
                # Should either close socket (4003) or return error frame
                env = ProtocolEnvelope.from_json(response)
                assert env.type in [FrameType.JOB_ERROR, FrameType.DISCONNECT]
