"""
Shared Pytest Fixtures and Simulators for Viento E2E Test Suite.

Provides:
- Progressive capability detection (viento.server)
- High-fidelity MockEdgeWorker simulator for reverse tunnel and job execution
- Shared FastAPI TestClient and httpx AsyncClient fixtures
- Protocol envelope generators and sequence verifiers
"""

import os
import sys
import time
import uuid
from typing import List, Optional

import pytest

# Handle Python 3.14 Windows ujson DLL load edge case if present
try:
    import ujson  # noqa: F401
except ImportError:
    sys.modules["ujson"] = None

from pydantic import SecretStr

from viento.protocol.envelope import (
    FrameType,
    HelloPayload,
    ProtocolEnvelope,
    RegisterPayload,
)

# ---------------------------------------------------------------------------
# Server Implementation Availability Check (Progressive Testability)
# ---------------------------------------------------------------------------

try:
    import viento.server  # noqa: F401
    from viento.server.app import create_app
    from viento.server.config import ServerConfig

    HAS_SERVER = True
except (ImportError, AttributeError):
    HAS_SERVER = False
    create_app = None
    ServerConfig = None

require_server = pytest.mark.skipif(
    not HAS_SERVER,
    reason="viento.server not yet implemented (optional server extras)",
)


# ---------------------------------------------------------------------------
# Mock Edge Worker Simulator
# ---------------------------------------------------------------------------


class MockEdgeWorker:
    """
    High-fidelity edge worker simulator adhering strictly to Wire Protocol 1.0.

    Simulates the Edge Worker Runtime (`viento run`):
    - 5-step handshake: HELLO -> WELCOME -> REGISTER -> REGISTER_ACK -> SESSION_READY
    - Heartbeat keepalive reporting
    - OpenAI-compatible job execution (streaming TOKEN_CHUNK and non-streaming)
    - Embedding computation and response
    - Job cancellation and CANCEL_ACK
    """

    def __init__(
        self,
        node_name: str = "mock-worker-node",
        models: Optional[List[str]] = None,
        auth_key: Optional[str] = None,
        max_concurrency: int = 4,
    ):
        self.node_name = node_name
        self.models = models or ["llama3:latest", "phi3:mini"]
        self.auth_key = auth_key
        self.max_concurrency = max_concurrency

        self.runtime_id = f"rt_{uuid.uuid4().hex[:8]}"
        self.session_id: Optional[str] = None
        self.api_key: Optional[str] = None
        self.status: str = "disconnected"

        self.outgoing_sequence = 0
        self.expected_incoming_sequence = 0
        self.active_jobs = 0

        self.inbox: List[ProtocolEnvelope] = []
        self.outbox: List[ProtocolEnvelope] = []
        self.cancelled_jobs: set = set()

    def get_next_sequence(self) -> int:
        seq = self.outgoing_sequence
        self.outgoing_sequence += 1
        return seq

    def create_hello_envelope(self) -> ProtocolEnvelope:
        """Construct canonical HELLO frame."""
        payload = HelloPayload(
            runtime_id=self.runtime_id,
            version="1.0.0",
            auth_key=SecretStr(self.auth_key) if self.auth_key else None,
            session_id=self.session_id,
        )
        env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.HELLO,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=self.get_next_sequence(),
            timestamp=time.time(),
            session_id=self.session_id,
            payload=payload.model_dump(),
        )
        self.outbox.append(env)
        return env

    def handle_welcome(self, envelope: ProtocolEnvelope) -> None:
        """Process incoming WELCOME frame from gateway."""
        assert envelope.type == FrameType.WELCOME, f"Expected WELCOME, got {envelope.type}"
        payload = envelope.payload
        self.session_id = payload.get("session_id")
        self.status = "welcomed"
        self.expected_incoming_sequence = envelope.sequence + 1
        self.inbox.append(envelope)

    def create_register_envelope(self) -> ProtocolEnvelope:
        """Construct canonical REGISTER frame advertising hardware and models."""
        from viento.protocol.envelope import HardwareSpecs, ModelInfo

        hardware = HardwareSpecs(
            gpu_name="NVIDIA GeForce RTX 4090",
            vram_total_mb=24576,
            cpu_count=16,
            ram_total_mb=65536,
        )
        models_info = [
            ModelInfo(
                id=m,
                name=m,
                status="ready",
                backend="ollama",
            )
            for m in self.models
        ]
        payload = RegisterPayload(
            runtime_name=self.node_name,
            hardware=hardware,
            models=models_info,
            supported_models=self.models,
        )
        env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.REGISTER,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=self.get_next_sequence(),
            timestamp=time.time(),
            session_id=self.session_id,
            payload=payload.model_dump(),
        )
        self.outbox.append(env)
        return env

    def handle_register_ack(self, envelope: ProtocolEnvelope) -> None:
        """Process incoming REGISTER_ACK frame from gateway."""
        assert envelope.type == FrameType.REGISTER_ACK
        self.status = "registered"
        self.expected_incoming_sequence = envelope.sequence + 1
        self.inbox.append(envelope)

    def handle_session_ready(self, envelope: ProtocolEnvelope) -> None:
        """Process incoming SESSION_READY frame from gateway."""
        assert envelope.type == FrameType.SESSION_READY
        raw_key = envelope.payload.get("api_key")
        self.api_key = (
            raw_key.get_secret_value() if hasattr(raw_key, "get_secret_value") else str(raw_key)
        )
        self.status = "ready"
        self.expected_incoming_sequence = envelope.sequence + 1
        self.inbox.append(envelope)

    def create_heartbeat_envelope(self) -> ProtocolEnvelope:
        """Construct periodic HEARTBEAT frame."""
        env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.HEARTBEAT,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=self.get_next_sequence(),
            timestamp=time.time(),
            session_id=self.session_id,
            payload={
                "active_jobs": self.active_jobs,
                "metrics": {
                    "cpu_usage_pct": 12.5,
                    "ram_usage_mb": 4096,
                    "gpu_vram_used_mb": 6144,
                },
            },
        )
        self.outbox.append(env)
        return env

    def handle_heartbeat_ack(self, envelope: ProtocolEnvelope) -> None:
        """Process incoming HEARTBEAT_ACK from gateway."""
        assert envelope.type == FrameType.HEARTBEAT_ACK
        self.expected_incoming_sequence = envelope.sequence + 1
        self.inbox.append(envelope)

    def execute_job(
        self,
        envelope: ProtocolEnvelope,
        tokens: Optional[List[str]] = None,
    ) -> List[ProtocolEnvelope]:
        """
        Simulate LLM response for a JOB_REQUEST frame.
        Emits: JOB_ACK, TOKEN_CHUNK(s), and JOB_COMPLETE.
        """
        assert envelope.type == FrameType.JOB_REQUEST
        self.expected_incoming_sequence = envelope.sequence + 1
        self.inbox.append(envelope)

        job_id = envelope.job_id or f"job_{uuid.uuid4().hex[:8]}"
        request_id = envelope.request_id

        responses: List[ProtocolEnvelope] = []

        # 1. JOB_ACK
        ack = ProtocolEnvelope(
            version="1.0",
            type=FrameType.JOB_ACK,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=self.get_next_sequence(),
            timestamp=time.time(),
            job_id=job_id,
            request_id=request_id,
            session_id=self.session_id,
            payload={"status": "accepted", "queue_position": 0},
        )
        responses.append(ack)

        # 2. TOKEN_CHUNK frames
        sample_tokens = tokens or ["Hello", ", ", "this", " is", " Viento", "!"]
        for idx, delta in enumerate(sample_tokens):
            if job_id in self.cancelled_jobs:
                break
            chunk = ProtocolEnvelope(
                version="1.0",
                type=FrameType.TOKEN_CHUNK,
                message_id=f"msg_{uuid.uuid4().hex[:8]}",
                sequence=self.get_next_sequence(),
                timestamp=time.time(),
                job_id=job_id,
                request_id=request_id,
                session_id=self.session_id,
                payload={"delta": delta, "index": idx, "finish_reason": None},
            )
            responses.append(chunk)

        # 3. JOB_COMPLETE frame (if not cancelled)
        if job_id not in self.cancelled_jobs:
            complete = ProtocolEnvelope(
                version="1.0",
                type=FrameType.JOB_COMPLETE,
                message_id=f"msg_{uuid.uuid4().hex[:8]}",
                sequence=self.get_next_sequence(),
                timestamp=time.time(),
                job_id=job_id,
                request_id=request_id,
                session_id=self.session_id,
                payload={
                    "finish_reason": "stop",
                    "prompt_tokens": 15,
                    "completion_tokens": len(sample_tokens),
                    "total_tokens": 15 + len(sample_tokens),
                },
            )
            responses.append(complete)

        self.outbox.extend(responses)
        return responses

    def handle_cancel_job(self, envelope: ProtocolEnvelope) -> ProtocolEnvelope:
        """Process incoming CANCEL_JOB from gateway and emit CANCEL_ACK."""
        assert envelope.type == FrameType.CANCEL_JOB
        self.expected_incoming_sequence = envelope.sequence + 1
        self.inbox.append(envelope)

        job_id = envelope.job_id
        if job_id:
            self.cancelled_jobs.add(job_id)

        ack = ProtocolEnvelope(
            version="1.0",
            type=FrameType.CANCEL_ACK,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=self.get_next_sequence(),
            timestamp=time.time(),
            job_id=job_id,
            request_id=envelope.request_id,
            session_id=self.session_id,
            payload={"status": "cancelled"},
        )
        self.outbox.append(ack)
        return ack

    def execute_embedding(
        self,
        envelope: ProtocolEnvelope,
    ) -> ProtocolEnvelope:
        """Simulate embedding calculation for EMBEDDING_REQUEST."""
        assert envelope.type == FrameType.EMBEDDING_REQUEST
        self.expected_incoming_sequence = envelope.sequence + 1
        self.inbox.append(envelope)

        model = envelope.payload.get("model", "nomic-embed-text")
        inputs = envelope.payload.get("input", ["test"])
        if isinstance(inputs, str):
            inputs = [inputs]

        # Return mock 384-dimensional vector per input
        embeddings = [[0.01 * (i + 1) for _ in range(384)] for i in range(len(inputs))]

        resp = ProtocolEnvelope(
            version="1.0",
            type=FrameType.EMBEDDING_RESPONSE,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=self.get_next_sequence(),
            timestamp=time.time(),
            job_id=envelope.job_id,
            request_id=envelope.request_id,
            session_id=self.session_id,
            payload={
                "model": model,
                "embeddings": embeddings,
                "prompt_tokens": len(inputs) * 4,
                "total_tokens": len(inputs) * 4,
            },
        )
        self.outbox.append(resp)
        return resp


# ---------------------------------------------------------------------------
# Pytest Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_worker():
    """Provides an isolated MockEdgeWorker instance."""
    return MockEdgeWorker()


@pytest.fixture
def mock_worker_mesh():
    """Provides a multi-worker mesh with distinct and shared models."""
    return {
        "worker_a": MockEdgeWorker(
            node_name="node-gpu-1",
            models=["llama3:latest", "mistral:7b"],
        ),
        "worker_b": MockEdgeWorker(
            node_name="node-gpu-2",
            models=["llama3:latest", "qwen2.5:0.5b"],
        ),
        "worker_c": MockEdgeWorker(
            node_name="node-cpu-3",
            models=["nomic-embed-text"],
        ),
    }


@pytest.fixture
def clean_env(monkeypatch):
    """Ensures environment is free of Viento server configuration variables."""
    for key in list(os.environ.keys()):
        if key.startswith("VIENTO_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def server_app():
    """Provides a fresh FastAPI server instance if implemented."""
    if not HAS_SERVER:
        pytest.skip("viento.server is not yet implemented (server extras)")
    config = ServerConfig(host="127.0.0.1", port=8000)
    return create_app(config)
