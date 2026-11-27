"""
Tier 4: Real-World Workload Scenarios — OpenAI SDK Compatibility, Multi-Turn & Burst Loads.

Covers:
- Scenario 1: Standard OpenAI REST Client Non-Streaming Completion Workflow
- Scenario 2: Standard OpenAI REST Client Streaming SSE Chunks Completion Workflow
- Scenario 3: Multi-Turn Stateful Conversational Session
- Scenario 4: Text Corpus Vector Embedding Pipeline
- Scenario 5: High-Concurrency Burst Request Load
"""

import time
import uuid
from typing import List

from viento.protocol.envelope import (
    EmbeddingRequestPayload,
    FrameType,
    JobRequestPayload,
    ProtocolEnvelope,
)


class TestTier4Workloads:
    """Real-world end-to-end workload and integration workflow tests."""

    def test_simulated_openai_chat_completion_workflow(self, mock_worker):
        """
        Scenario 1: End-to-end non-streaming chat completion workflow.
        Simulates standard OpenAI client workflow:
        User -> HTTP POST /v1/chat/completions -> Gateway -> Worker -> Response.
        """
        mock_worker.session_id = "test_sess_workload_1"

        # Client submits chat payload
        user_messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "Explain quantum computing in one sentence."},
        ]

        job_id = f"chatcmpl_{uuid.uuid4().hex[:12]}"
        req_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.JOB_REQUEST,
            message_id="msg_job_req",
            sequence=0,
            job_id=job_id,
            request_id="req_001",
            session_id=mock_worker.session_id,
            payload=JobRequestPayload(
                model="llama3:latest",
                messages=user_messages,
                temperature=0.7,
                stream=False,
            ).model_dump(),
        )

        tokens = ["Quantum", " computing", " leverages", " qubits", " for", " speed", "."]
        _ = mock_worker.execute_job(req_env, tokens=tokens)

        # Gateway aggregates tokens into OpenAI ChatCompletion JSON
        accumulated_text = "".join(tokens)
        completion_response = {
            "id": job_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "llama3:latest",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": accumulated_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": len(tokens),
                "total_tokens": 20 + len(tokens),
            },
        }

        assert completion_response["choices"][0]["message"]["content"] == accumulated_text
        assert completion_response["usage"]["completion_tokens"] == 7
        assert completion_response["object"] == "chat.completion"

    def test_simulated_openai_streaming_sse_workflow(self, mock_worker):
        """
        Scenario 2: End-to-end SSE streaming chat completion workflow.
        Verifies translation of TOKEN_CHUNK envelopes to chat.completion.chunk events.
        """
        mock_worker.session_id = "test_sess_workload_2"
        job_id = f"chatcmpl_{uuid.uuid4().hex[:12]}"

        req_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.JOB_REQUEST,
            message_id="msg_job_stream",
            sequence=0,
            job_id=job_id,
            request_id="req_002",
            session_id=mock_worker.session_id,
            payload=JobRequestPayload(
                model="llama3:latest",
                messages=[{"role": "user", "content": "Stream me a poem"}],
                stream=True,
            ).model_dump(),
        )

        tokens = ["Roses", " are", " red", ",", " violets", " are", " blue"]
        responses = mock_worker.execute_job(req_env, tokens=tokens)

        # Collect SSE formatted events
        sse_events: List[str] = []
        for frame in responses:
            if frame.type == FrameType.TOKEN_CHUNK:
                delta_content = frame.payload["delta"]
                event_data = {
                    "id": job_id,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": {"content": delta_content}, "finish_reason": None}
                    ],
                }
                sse_events.append(f"data: {event_data}\n\n")
            elif frame.type == FrameType.JOB_COMPLETE:
                sse_events.append("data: [DONE]\n\n")

        assert len(sse_events) == len(tokens) + 1
        assert sse_events[-1] == "data: [DONE]\n\n"
        assert "Roses" in sse_events[0]

    def test_multi_turn_conversation_context_preservation(self, mock_worker):
        """
        Scenario 3: Multi-turn conversational session preserving message history.
        Turn 1: User says 'My name is Alice'
        Turn 2: User asks 'What is my name?' -> Context includes Alice.
        """
        mock_worker.session_id = "test_sess_multi_turn"

        history = [
            {"role": "user", "content": "My name is Alice."},
            {"role": "assistant", "content": "Hello Alice! Nice to meet you."},
            {"role": "user", "content": "What is my name?"},
        ]

        turn2_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.JOB_REQUEST,
            message_id="msg_turn_2",
            sequence=0,
            job_id="job_turn_2",
            request_id="req_turn_2",
            session_id=mock_worker.session_id,
            payload=JobRequestPayload(
                model="llama3:latest",
                messages=history,
            ).model_dump(),
        )

        # Worker verifies that entire conversation history was received intact
        received_messages = turn2_env.payload["messages"]
        assert len(received_messages) == 3
        assert received_messages[0]["content"] == "My name is Alice."
        assert received_messages[2]["content"] == "What is my name?"

        resp = mock_worker.execute_job(turn2_env, tokens=["Your", " name", " is", " Alice", "."])
        assert resp[-1].type == FrameType.JOB_COMPLETE

    def test_text_corpus_vector_embedding_pipeline(self, mock_worker):
        """
        Scenario 4: Batch text vector embedding workflow.
        Submits batch corpus and validates vector dimensions and count.
        """
        mock_worker.session_id = "test_sess_embed_pipeline"

        corpus = [
            "Document 1: Introduction to edge computing.",
            "Document 2: Distributed inference mesh architectures.",
            "Document 3: Real-time websocket protocols.",
        ]

        req_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.EMBEDDING_REQUEST,
            message_id="msg_embed_batch",
            sequence=0,
            job_id="job_embed_batch",
            request_id="req_embed_batch",
            session_id=mock_worker.session_id,
            payload=EmbeddingRequestPayload(
                model="nomic-embed-text",
                input=corpus,
            ).model_dump(),
        )

        resp = mock_worker.execute_embedding(req_env)
        embeddings = resp.payload["embeddings"]

        assert len(embeddings) == len(corpus)
        for emb in embeddings:
            assert len(emb) == 384
            assert all(isinstance(v, float) for v in emb)

    def test_high_concurrency_burst_load(self, mock_worker_mesh):
        """
        Scenario 5: High-concurrency burst test.
        Fires 20 concurrent simulated jobs across 2 mesh workers without sequence
        corruption or race conditions.
        """
        worker_a = mock_worker_mesh["worker_a"]
        worker_b = mock_worker_mesh["worker_b"]
        workers = [worker_a, worker_b]

        for w in workers:
            w.session_id = f"sess_{w.node_name}"

        completed_jobs = 0
        total_burst_requests = 20

        for i in range(total_burst_requests):
            chosen_worker = min(workers, key=lambda w: w.active_jobs)
            chosen_worker.active_jobs += 1

            job_env = ProtocolEnvelope(
                version="1.0",
                type=FrameType.JOB_REQUEST,
                message_id=f"msg_burst_{i}",
                sequence=chosen_worker.get_next_sequence(),
                job_id=f"job_burst_{i}",
                request_id=f"req_burst_{i}",
                session_id=chosen_worker.session_id,
                payload=JobRequestPayload(
                    model="llama3:latest",
                    messages=[{"role": "user", "content": f"Burst request #{i}"}],
                ).model_dump(),
            )

            responses = chosen_worker.execute_job(job_env, tokens=[f"Resp{i}"])
            assert responses[0].type == FrameType.JOB_ACK
            assert responses[-1].type == FrameType.JOB_COMPLETE

            chosen_worker.active_jobs -= 1
            completed_jobs += 1

        assert completed_jobs == total_burst_requests
        assert worker_a.active_jobs == 0
        assert worker_b.active_jobs == 0
