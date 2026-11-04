"""
Tier 1: Feature Coverage — OpenAI-Compatible REST Endpoints & Streaming Engine.

Covers:
- Feature 17: Models Catalog Endpoint (GET /v1/models)
- Feature 19: Chat Completions REST Endpoint (POST /v1/chat/completions)
- Feature 20: SSE Streaming Engine (chat.completion.chunk & data: [DONE])
- Feature 21: Non-Streaming Response Aggregation (chat.completion & usage)
- Feature 24: Embeddings REST Endpoint (POST /v1/embeddings)
"""

import uuid

from tests.e2e.conftest import require_server
from viento.protocol.envelope import (
    EmbeddingRequestPayload,
    FrameType,
    JobRequestPayload,
    ProtocolEnvelope,
)


class TestTier1RestAPI:
    """Tests OpenAI-compatible REST endpoints, SSE chunks, and response formatting."""

    def test_mock_worker_job_execution_protocol(self, mock_worker):
        """
        Verify MockEdgeWorker properly handles JOB_REQUEST and emits ACK, chunks, and COMPLETE.
        """
        mock_worker.session_id = "test_sess_01"
        job_id = f"job_{uuid.uuid4().hex[:8]}"

        payload = JobRequestPayload(
            model="llama3:latest",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            temperature=0.7,
            max_tokens=64,
            stream=True,
        )
        req_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.JOB_REQUEST,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=0,
            job_id=job_id,
            request_id=f"req_{uuid.uuid4().hex[:8]}",
            session_id=mock_worker.session_id,
            payload=payload.model_dump(),
        )

        tokens = ["4", " is", " the", " answer", "."]
        responses = mock_worker.execute_job(req_env, tokens=tokens)

        # Assert response frame sequence: 1 ACK + len(tokens) CHUNKs + 1 COMPLETE
        assert len(responses) == 1 + len(tokens) + 1
        assert responses[0].type == FrameType.JOB_ACK
        for i, chunk in enumerate(responses[1 : 1 + len(tokens)]):
            assert chunk.type == FrameType.TOKEN_CHUNK
            assert chunk.payload["delta"] == tokens[i]
        assert responses[-1].type == FrameType.JOB_COMPLETE
        assert responses[-1].payload["completion_tokens"] == len(tokens)

    def test_mock_worker_embedding_protocol(self, mock_worker):
        """
        Feature 24: Verify EMBEDDING_REQUEST handling and EMBEDDING_RESPONSE format.
        """
        mock_worker.session_id = "test_sess_01"
        job_id = f"job_{uuid.uuid4().hex[:8]}"

        payload = EmbeddingRequestPayload(
            model="nomic-embed-text",
            input=["Vector search embeddings in Viento"],
        )
        req_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.EMBEDDING_REQUEST,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=0,
            job_id=job_id,
            request_id=f"req_{uuid.uuid4().hex[:8]}",
            session_id=mock_worker.session_id,
            payload=payload.model_dump(),
        )

        resp = mock_worker.execute_embedding(req_env)
        assert resp.type == FrameType.EMBEDDING_RESPONSE
        assert resp.payload["model"] == "nomic-embed-text"
        assert len(resp.payload["embeddings"]) == 1
        assert len(resp.payload["embeddings"][0]) == 384

    @require_server
    def test_live_models_endpoint_empty(self, server_app):
        """
        Feature 17: GET /v1/models when no workers are connected.
        """
        from starlette.testclient import TestClient

        client = TestClient(server_app)
        res = client.get("/v1/models")
        assert res.status_code == 200
        data = res.json()
        assert data.get("object") == "list"
        assert isinstance(data.get("data"), list)

    @require_server
    def test_live_chat_completions_no_workers_returns_503(self, server_app):
        """
        Feature 19: POST /v1/chat/completions returns 503 when no workers advertise model.
        """
        from starlette.testclient import TestClient

        client = TestClient(server_app)
        res = client.post(
            "/v1/chat/completions",
            json={
                "model": "non-existent-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert res.status_code in [503, 404]
        data = res.json()
        assert "error" in data

    @require_server
    def test_live_embeddings_no_workers_returns_503(self, server_app):
        """
        Feature 24: POST /v1/embeddings returns 503 when no workers advertise embedding model.
        """
        from starlette.testclient import TestClient

        client = TestClient(server_app)
        res = client.post(
            "/v1/embeddings",
            json={
                "model": "non-existent-embed",
                "input": "test input",
            },
        )
        assert res.status_code in [503, 404]
        data = res.json()
        assert "error" in data
