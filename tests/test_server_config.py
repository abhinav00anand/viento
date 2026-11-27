"""
Server configuration and URL normalization test suite.

Target Components:
1. normalize_server_url (IPv6, basic auth, custom subpaths, query strings, fragments, invalid inputs)
2. ConfigManager & defaults.py serialization (TOML roundtrip, boolean types, secret leakage)
3. ConnectionManager.send_embedding_response (wire envelope, extra='forbid', monotonic sequence, scheduler integration)
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

import viento.config.loader as loader_mod
from viento.backends.base import EmbeddingResult
from viento.config.defaults import normalize_server_url
from viento.config.loader import ConfigManager, RuntimeState, VientoConfig
from viento.connection.manager import ConnectionManager
from viento.protocol.envelope import (
    EmbeddingResponsePayload,
    FrameType,
    ProtocolEnvelope,
)
from viento.scheduler.scheduler import JobScheduler

# ===========================================================================
# 1. Adversarial Tests for normalize_server_url
# ===========================================================================


class TestNormalizeServerUrlAdversarial:
    def test_ipv6_with_explicit_schemes(self):
        """IPv6 with explicit schemes should parse netloc correctly."""
        ws, http = normalize_server_url("http://[::1]:8000")
        assert ws == "ws://[::1]:8000/ws/runtime"
        assert http == "http://[::1]:8000"

        ws2, http2 = normalize_server_url("https://[::1]:8443/ws/runtime")
        assert ws2 == "wss://[::1]:8443/ws/runtime"
        assert http2 == "https://[::1]:8443"

        ws3, http3 = normalize_server_url("http://[2001:db8::1]:8080/custom")
        assert ws3 == "ws://[2001:db8::1]:8080/custom/ws/runtime"
        assert http3 == "http://[2001:db8::1]:8080/custom"

    def test_schemeless_ipv6_loopback_normalized_to_local(self):
        """Verify schemeless IPv6 loopback ([::1]:8000 and ::1) maps to local ws:// and http://."""
        ws_bracketed, http_bracketed = normalize_server_url("[::1]:8000")
        assert ws_bracketed == "ws://[::1]:8000/ws/runtime"
        assert http_bracketed == "http://[::1]:8000"

        ws_raw_ipv6, http_raw_ipv6 = normalize_server_url("::1")
        assert ws_raw_ipv6 == "ws://[::1]/ws/runtime"
        assert http_raw_ipv6 == "http://[::1]"

    def test_basic_auth_in_urls(self):
        """Basic authentication credentials in URLs should be preserved in netloc."""
        # Explicit scheme with basic auth
        ws, http = normalize_server_url("http://user:pass@localhost:8000")
        assert ws == "ws://user:pass@localhost:8000/ws/runtime"
        assert http == "http://user:pass@localhost:8000"

        # Explicit HTTPS with basic auth
        ws2, http2 = normalize_server_url("https://admin:secret_token@gateway.com:8443/ws/runtime")
        assert ws2 == "wss://admin:secret_token@gateway.com:8443/ws/runtime"
        assert http2 == "https://admin:secret_token@gateway.com:8443"

        # Schemeless with basic auth:
        ws3, http3 = normalize_server_url("user:pass@localhost:8000")
        assert "user:pass@localhost:8000" in ws3
        assert ws3 == "ws://user:pass@localhost:8000/ws/runtime"
        assert http3 == "http://user:pass@localhost:8000"

    def test_custom_subpaths_and_slashes(self):
        """Verify custom gateway subpaths, trailing slashes, and endpoint normalization."""
        # Subpath without trailing slash
        ws, http = normalize_server_url("http://localhost:8000/custom/subpath")
        assert ws == "ws://localhost:8000/custom/subpath/ws/runtime"
        assert http == "http://localhost:8000/custom/subpath"

        # Trailing slash
        ws2, http2 = normalize_server_url("https://gateway.example.com/api/v1/gateway/")
        assert ws2 == "wss://gateway.example.com/api/v1/gateway/ws/runtime"
        assert http2 == "https://gateway.example.com/api/v1/gateway"

        # Already ending in /ws/runtime
        ws3, http3 = normalize_server_url("https://gateway.example.com/ws/runtime")
        assert ws3 == "wss://gateway.example.com/ws/runtime"
        assert http3 == "https://gateway.example.com"

        # Already ending in /ws/runtime/ (trailing slash)
        ws4, http4 = normalize_server_url("https://gateway.example.com/ws/runtime/")
        assert ws4 == "wss://gateway.example.com/ws/runtime"
        assert http4 == "https://gateway.example.com"

        # Prefix path ending in /ws/runtime
        ws5, http5 = normalize_server_url("http://localhost:8000/mesh/ws/runtime")
        assert ws5 == "ws://localhost:8000/mesh/ws/runtime"
        assert http5 == "http://localhost:8000/mesh"

        # Alias /ws
        ws6, http6 = normalize_server_url("http://localhost:8000/ws")
        assert ws6 == "ws://localhost:8000/ws/runtime"
        assert http6 == "http://localhost:8000"

        # Alias /v1
        ws7, http7 = normalize_server_url("http://localhost:8000/v1")
        assert ws7 == "ws://localhost:8000/ws/runtime"
        assert http7 == "http://localhost:8000"

    def test_query_parameters_and_fragments(self):
        """Query strings must be preserved in ws_url and stripped from base http_url; fragments stripped from both."""
        raw = "http://localhost:8000/gateway?token=xyz123&region=us-east#heading"
        ws, http = normalize_server_url(raw)
        assert ws == "ws://localhost:8000/gateway/ws/runtime?token=xyz123&region=us-east"
        assert http == "http://localhost:8000/gateway"
        assert "#heading" not in ws
        assert "#heading" not in http
        assert "?" not in http

    @pytest.mark.parametrize(
        "empty_input",
        ["", "   ", "\t\r\n", None, 12345, [], {}],
    )
    def test_empty_and_non_string_inputs_raise_value_error(self, empty_input):
        with pytest.raises(ValueError, match="Server URL cannot be empty"):
            normalize_server_url(empty_input)

    @pytest.mark.parametrize(
        "invalid_scheme",
        [
            "ftp://localhost:8000",
            "ssh://gateway.com",
            "file:///etc/passwd",
            "javascript://alert(1)",
            "gopher://localhost:70",
        ],
    )
    def test_unsupported_schemes_raise_value_error(self, invalid_scheme):
        with pytest.raises(ValueError, match="Invalid URL scheme"):
            normalize_server_url(invalid_scheme)

    def test_non_hierarchical_uri_rejected(self):
        """Verify non-hierarchical URIs without :// (e.g. javascript:, data:, ::::) raise ValueError."""
        with pytest.raises(ValueError, match="non-hierarchical|invalid host:port|requires '://'"):
            normalize_server_url("javascript:alert(1)")
        with pytest.raises(ValueError, match="non-hierarchical|invalid host:port|requires '://'"):
            normalize_server_url("data:text/html")
        with pytest.raises(ValueError, match="non-hierarchical|invalid host:port|missing hostname"):
            normalize_server_url("::::")

    @pytest.mark.parametrize(
        "missing_host",
        [
            "http://",
            "https://",
            "ws://",
            "wss://",
            "http:///ws/runtime",
            "http://:8000",
            "https://:443",
            "ws://:8000",
            ":8000",
        ],
    )
    def test_missing_hostname_raises_value_error(self, missing_host):
        with pytest.raises(ValueError, match="missing hostname or network location"):
            normalize_server_url(missing_host)


# ===========================================================================
# 2. Adversarial Tests for ConfigManager & TOML Serialization
# ===========================================================================


class TestConfigManagerAdversarial:
    def test_toml_roundtrip_all_types(self, tmp_path):
        """Verify roundtrip persistence across all fields and primitive types."""
        cm = ConfigManager(base_dir=tmp_path)
        cfg = VientoConfig(
            server_url="ws://192.168.1.50:8000/ws/runtime",
            http_url="http://192.168.1.50:8000",
            model_backend="vllm",
            ollama_url="http://localhost:11434",
            vllm_url="http://localhost:8000/v1",
            llamacpp_url="http://localhost:8080",
            node_name="node-adversarial-test",
            max_concurrency=7,
            max_queue_depth=120,
            heartbeat_interval=10.0,
            heartbeat_deadline=35.0,
            job_timeout=300.0,
            token_ttl=1800.0,
            log_level="DEBUG",
            log_json=True,
            reconnect_base_delay=2.5,
            reconnect_max_delay=45.0,
            reconnect_jitter_factor=0.35,
        )
        cm.save_config(cfg)

        reloaded = cm.load_config()
        assert reloaded.server_url == "ws://192.168.1.50:8000/ws/runtime"
        assert reloaded.http_url == "http://192.168.1.50:8000"
        assert reloaded.model_backend == "vllm"
        assert reloaded.node_name == "node-adversarial-test"
        assert reloaded.max_concurrency == 7
        assert reloaded.max_queue_depth == 120
        assert reloaded.heartbeat_interval == 10.0
        assert reloaded.heartbeat_deadline == 35.0
        assert reloaded.job_timeout == 300.0
        assert reloaded.token_ttl == 1800.0
        assert reloaded.log_level == "DEBUG"
        assert reloaded.log_json is True
        assert reloaded.reconnect_base_delay == 2.5
        assert reloaded.reconnect_max_delay == 45.0
        assert reloaded.reconnect_jitter_factor == 0.35

    def test_bootstrap_key_secret_never_persisted_to_disk(self, tmp_path):
        """Confirm bootstrap_key is purged by to_dict() and never written in plaintext."""
        cm = ConfigManager(base_dir=tmp_path)
        cfg = VientoConfig(bootstrap_key="vnt_secret_super_critical_never_save")
        cm.save_config(cfg)

        # Inspect raw disk file
        raw_toml = (tmp_path / "config.toml").read_text(encoding="utf-8")
        assert "vnt_secret_super_critical_never_save" not in raw_toml
        assert "bootstrap_key" not in raw_toml

        # Test update_config as well
        cm.update_config(bootstrap_key="vnt_secret_updated_never_save")
        raw_toml_after_update = (tmp_path / "config.toml").read_text(encoding="utf-8")
        assert "vnt_secret_updated_never_save" not in raw_toml_after_update
        assert "bootstrap_key" not in raw_toml_after_update

        # Reload must have empty bootstrap_key
        reloaded = cm.load_config()
        assert reloaded.bootstrap_key == ""

    def test_manual_fallback_serializer_booleans_and_secrets(self, tmp_path, monkeypatch):
        """Force manual TOML serializer fallback (tomli_w = None) and check formatting."""
        monkeypatch.setattr(loader_mod, "tomli_w", None)

        cm = ConfigManager(base_dir=tmp_path)
        # Test True boolean
        cm.update_config(
            log_json=True,
            server_url="ws://fallback.local:8000/ws/runtime",
            bootstrap_key="leaked_key?",
        )
        raw_toml = (tmp_path / "config.toml").read_text(encoding="utf-8")
        assert "log_json = true" in raw_toml
        assert "leaked_key?" not in raw_toml

        reloaded = cm.load_config()
        assert reloaded.log_json is True
        assert reloaded.server_url == "ws://fallback.local:8000/ws/runtime"
        assert reloaded.bootstrap_key == ""

        # Test False boolean
        cm.update_config(log_json=False)
        raw_toml2 = (tmp_path / "config.toml").read_text(encoding="utf-8")
        assert "log_json = false" in raw_toml2
        reloaded2 = cm.load_config()
        assert reloaded2.log_json is False

    def test_runtime_state_active_key_stripped_from_disk(self, tmp_path):
        """Ensure ephemeral active_key is omitted from runtime.json persistence."""
        cm = ConfigManager(base_dir=tmp_path)
        state = RuntimeState(
            session_id="sess_adv_123",
            active_key="vnt_tmp_super_secret_session_key",
            status="running",
        )
        cm.save_runtime_state(state)

        raw_json = (tmp_path / "runtime.json").read_text(encoding="utf-8")
        assert "vnt_tmp_super_secret_session_key" not in raw_json
        assert "active_key" not in raw_json

        reloaded = cm.load_runtime_state()
        assert reloaded.session_id == "sess_adv_123"
        assert reloaded.active_key is None

    def test_config_corrupted_file_recovery(self, tmp_path):
        """Corrupted or invalid TOML files should fail gracefully to default VientoConfig."""
        cm = ConfigManager(base_dir=tmp_path)
        (tmp_path / "config.toml").write_text("malformed = = = toml line\n", encoding="utf-8")
        recovered = cm.load_config()
        assert isinstance(recovered, VientoConfig)
        assert recovered.server_url == ""


# ===========================================================================
# 3. Adversarial Tests for ConnectionManager.send_embedding_response
# ===========================================================================


class TestSendEmbeddingResponseAdversarial:
    @pytest.mark.asyncio
    async def test_wire_envelope_structure_and_types(self):
        """Verify strict conformance of EMBEDDING_RESPONSE envelope and fields."""
        cfg = VientoConfig(server_url="ws://localhost:8000/ws/runtime")
        cm = ConnectionManager(config=cfg)
        cm.is_connected = True
        cm.session_id = "sess_adv_embed_99"
        cm.ws = AsyncMock()

        embeddings = [
            [0.0123, -0.456, 0.789],
            [-0.987, 0.654, -0.321],
        ]

        await cm.send_embedding_response(
            job_id="job_adv_emb_01",
            model="bge-large-en-v1.5",
            embeddings=embeddings,
            prompt_tokens=42,
            total_tokens=42,
            is_estimated=True,
            request_id="req_adv_emb_01",
        )

        assert cm.ws.send.called
        sent_raw = cm.ws.send.call_args[0][0]
        envelope = ProtocolEnvelope.from_json(sent_raw)

        # Outer envelope validations
        assert envelope.version == "1.0"
        assert envelope.type == FrameType.EMBEDDING_RESPONSE
        assert envelope.job_id == "job_adv_emb_01"
        assert envelope.request_id == "req_adv_emb_01"
        assert envelope.session_id == "sess_adv_embed_99"
        assert envelope.sequence == 0
        assert isinstance(envelope.timestamp, float)
        assert envelope.message_id.startswith("msg_")

        # Nested payload validations
        assert envelope.payload["model"] == "bge-large-en-v1.5"
        assert envelope.payload["embeddings"] == embeddings
        assert envelope.payload["prompt_tokens"] == 42
        assert envelope.payload["total_tokens"] == 42
        assert envelope.payload["is_estimated"] is True

    @pytest.mark.asyncio
    async def test_extra_forbid_on_payload_and_envelope(self):
        """Ensure extra fields are strictly forbidden by EmbeddingResponsePayload and ProtocolEnvelope."""
        # 1. Direct model validation with extra payload field
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            EmbeddingResponsePayload(
                model="test-embed",
                embeddings=[[0.1, 0.2]],
                prompt_tokens=5,
                total_tokens=5,
                is_estimated=False,
                unauthorized_extra_field="malicious_payload",
            )

        # 2. ProtocolEnvelope.from_json with injected extra payload field
        bad_wire = json.dumps(
            {
                "version": "1.0",
                "type": "embedding_response",
                "message_id": "msg_adv_test",
                "sequence": 1,
                "timestamp": 123456789.0,
                "session_id": "sess_1",
                "job_id": "job_1",
                "payload": {
                    "model": "test-embed",
                    "embeddings": [[0.1, 0.2]],
                    "prompt_tokens": 5,
                    "total_tokens": 5,
                    "is_estimated": False,
                    "forbidden_extra": "rejected",
                },
            }
        )
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ProtocolEnvelope.from_json(bad_wire)

        # 3. ProtocolEnvelope.from_json with injected extra top-level field
        bad_wire_top = json.dumps(
            {
                "version": "1.0",
                "type": "embedding_response",
                "message_id": "msg_adv_test",
                "sequence": 1,
                "timestamp": 123456789.0,
                "session_id": "sess_1",
                "job_id": "job_1",
                "top_level_injection": "rejected",
                "payload": {
                    "model": "test-embed",
                    "embeddings": [[0.1, 0.2]],
                    "prompt_tokens": 5,
                    "total_tokens": 5,
                    "is_estimated": False,
                },
            }
        )
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ProtocolEnvelope.from_json(bad_wire_top)

    @pytest.mark.asyncio
    async def test_sequence_monotonic_increment(self):
        """Enforce strict monotonic sequence progression across interleaved frames."""
        cfg = VientoConfig(server_url="ws://localhost:8000/ws/runtime")
        cm = ConnectionManager(config=cfg)
        cm.is_connected = True
        cm.session_id = "sess_seq_test"
        cm.ws = AsyncMock()

        for i in range(10):
            if i % 2 == 0:
                await cm.send_embedding_response(
                    job_id=f"job_{i}",
                    model="model_emb",
                    embeddings=[[0.1 * i]],
                )
            else:
                await cm.send_job_chunk(
                    job_id=f"job_{i}",
                    chunk=f"delta_{i}",
                )

            sent_raw = cm.ws.send.call_args[0][0]
            env = ProtocolEnvelope.from_json(sent_raw)
            assert (
                env.sequence == i
            ), f"Sequence anomaly at index {i}: got {env.sequence}, expected {i}"

    @pytest.mark.asyncio
    async def test_scheduler_integration_success_and_failures(self):
        """Stress-test scheduler.py:329 embedding dispatch, error handling, and cancellation."""
        backend = MagicMock()
        conn = MagicMock()
        conn.send_job_ack = AsyncMock()
        conn.send_embedding_response = AsyncMock()
        conn.send_job_error = AsyncMock()

        backend.embeddings.return_value = EmbeddingResult(
            embeddings=[[0.11, 0.22, 0.33]],
            prompt_tokens=15,
            total_tokens=15,
            is_estimated=False,
        )

        scheduler = JobScheduler(backend=backend, connection_manager=conn)

        # 1. Normal execution
        env = MagicMock()
        env.job_id = "job_sched_emb_ok"
        env.request_id = "req_sched_emb_ok"
        env.type = FrameType.EMBEDDING_REQUEST
        env.session_id = "sess_1"
        env.payload = {"model": "all-minilm", "input": ["Hello world"]}

        accepted = await scheduler.submit_job(env)
        assert accepted is True
        assert conn.send_job_ack.called

        await scheduler.start()
        await asyncio.sleep(0.05)
        await scheduler.stop()

        assert backend.embeddings.called
        assert conn.send_embedding_response.called
        call_kwargs = conn.send_embedding_response.call_args[1]
        assert call_kwargs["job_id"] == "job_sched_emb_ok"
        assert call_kwargs["model"] == "all-minilm"
        assert call_kwargs["embeddings"] == [[0.11, 0.22, 0.33]]
        assert call_kwargs["prompt_tokens"] == 15
        assert call_kwargs["total_tokens"] == 15
        assert call_kwargs["is_estimated"] is False
        assert call_kwargs["request_id"] == "req_sched_emb_ok"

        # 2. Failure execution: backend exception triggers send_job_error and suppresses send_embedding_response
        backend.embeddings.side_effect = ValueError("Backend model not found")
        conn.send_embedding_response.reset_mock()
        conn.send_job_error.reset_mock()

        scheduler_fail = JobScheduler(backend=backend, connection_manager=conn)
        env_fail = MagicMock()
        env_fail.job_id = "job_sched_emb_fail"
        env_fail.request_id = "req_sched_emb_fail"
        env_fail.type = FrameType.EMBEDDING_REQUEST
        env_fail.session_id = "sess_1"
        env_fail.payload = {"model": "missing-model", "input": ["Hello world"]}

        await scheduler_fail.submit_job(env_fail)
        await scheduler_fail.start()
        await asyncio.sleep(0.05)
        await scheduler_fail.stop()

        assert not conn.send_embedding_response.called
        assert conn.send_job_error.called
        err_kwargs = conn.send_job_error.call_args[1]
        assert err_kwargs["job_id"] == "job_sched_emb_fail"
        assert "Backend model not found" in err_kwargs["error"]
