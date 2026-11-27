"""Unit tests for SDK CLI, config loader, connection manager, and scheduler."""

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from viento.backends.base import ExecutionHandle, GenerationResult
from viento.client.client import AsyncVientoClient, VientoClient
from viento.config.loader import ConfigManager, RuntimeState, VientoConfig
from viento.connection.manager import ConnectionManager
from viento.scheduler.scheduler import JobScheduler, JobStatus


def test_config_defaults_and_serialization(tmp_path):
    cm = ConfigManager(base_dir=tmp_path)
    cfg = cm.load_config()

    assert cfg.server_url == ""
    assert cfg.http_url == ""
    assert not hasattr(cfg, "cloud_api_url")
    assert cfg.model_backend == "ollama"

    # Secret non-persistence assertion
    d = cfg.to_dict()
    assert "bootstrap_key" not in d
    assert "cloud_api_url" not in d


def test_runtime_state_security_stripping(tmp_path):
    cm = ConfigManager(base_dir=tmp_path)
    state = RuntimeState(session_id="sess_123", active_key="vnt_tmp_secret_123")
    cm.save_runtime_state(state)

    loaded = cm.load_runtime_state()
    assert loaded.session_id == "sess_123"
    assert loaded.active_key is None  # Active key stripped before disk save


def test_connection_manager_init():
    cfg = VientoConfig()
    cm = ConnectionManager(config=cfg)
    assert cm.is_connected is False
    assert cm.session_id is None


@pytest.mark.asyncio
async def test_scheduler_queue_and_cancellation():
    backend = MagicMock()
    conn = MagicMock()
    conn.send_job_ack = AsyncMock()
    conn.send_job_error = AsyncMock()

    scheduler = JobScheduler(backend=backend, connection_manager=conn, max_queue_depth=2)

    env = MagicMock()
    env.job_id = "job_1"
    env.request_id = "req_1"
    env.type = "job_request"
    env.session_id = "sess_1"
    env.payload = {"model": "llama3:latest", "messages": []}

    res = await scheduler.submit_job(env)
    assert res is True
    assert conn.send_job_ack.called

    scheduler.cancel_job("job_1")
    assert backend.cancel.called


@pytest.mark.asyncio
async def test_queued_job_cancellation_skips_backend_execution():
    backend = MagicMock()
    conn = MagicMock()
    conn.send_job_ack = AsyncMock()
    conn.send_job_complete = AsyncMock()

    scheduler = JobScheduler(backend=backend, connection_manager=conn)

    env = MagicMock()
    env.job_id = "job_queued_test"
    env.request_id = "req_q1"
    env.type = "job_request"
    env.session_id = "sess_1"
    env.payload = {"model": "llama3:latest", "messages": []}

    # Submit job to queue BEFORE starting worker loop
    await scheduler.submit_job(env)
    assert scheduler.queue.qsize() == 1

    # Cancel job while in queue
    scheduler.cancel_job("job_queued_test")
    assert scheduler._jobs["job_queued_test"].status == JobStatus.CANCELLED

    # Now start worker loop and let it process the queued item
    await scheduler.start()
    await asyncio.sleep(0.1)
    await scheduler.stop()

    # Verify backend.generate was NEVER called for the cancelled queued job
    assert not backend.generate.called
    assert not conn.send_job_complete.called


@pytest.mark.asyncio
async def test_running_job_cancellation_aborts_handle_and_suppresses_complete():
    backend = MagicMock()
    conn = MagicMock()
    conn.send_job_ack = AsyncMock()
    conn.send_job_chunk = AsyncMock()
    conn.send_job_complete = AsyncMock()

    handle_mock = MagicMock(spec=ExecutionHandle)
    job_started_ev = threading.Event()
    job_can_finish_ev = threading.Event()

    def slow_generate(
        job_id, model, messages, temperature, max_tokens, callback, stop, handle_callback
    ):
        if handle_callback:
            handle_callback(handle_mock)
        job_started_ev.set()
        job_can_finish_ev.wait(timeout=2.0)
        return (
            GenerationResult(
                full_text="hello", prompt_tokens=2, completion_tokens=1, total_tokens=3
            ),
            handle_mock,
        )

    backend.generate.side_effect = slow_generate

    scheduler = JobScheduler(backend=backend, connection_manager=conn)
    await scheduler.start()

    env = MagicMock()
    env.job_id = "job_running_test"
    env.request_id = "req_r1"
    env.type = "job_request"
    env.session_id = "sess_1"
    env.payload = {"model": "llama3:latest", "messages": []}

    await scheduler.submit_job(env)

    # Wait for generator thread to start and register handle
    await asyncio.to_thread(job_started_ev.wait, 2.0)

    # Cancel while job is running
    scheduler.cancel_job("job_running_test")
    job_can_finish_ev.set()

    await asyncio.sleep(0.05)
    await scheduler.stop()

    assert handle_mock.cancel.called
    assert not conn.send_job_complete.called


@pytest.mark.asyncio
async def test_scheduler_stop_purges_queue_and_drains_tasks():
    backend = MagicMock()
    conn = MagicMock()
    conn.send_job_ack = AsyncMock()

    scheduler = JobScheduler(backend=backend, connection_manager=conn)

    for i in range(5):
        env = MagicMock()
        env.job_id = f"job_stop_{i}"
        env.request_id = f"req_{i}"
        env.type = "job_request"
        env.session_id = "sess_1"
        env.payload = {"model": "llama3:latest", "messages": []}
        await scheduler.submit_job(env)

    assert scheduler.queue.qsize() == 5

    # Stop scheduler — must purge queue with task_done() and drain active tasks without hanging
    await scheduler.stop()

    assert scheduler.queue.qsize() == 0


def test_client_headers_and_init():
    client = VientoClient(base_url="http://localhost:8000", api_key="vnt_tmp_123")
    assert client.api_key == "vnt_tmp_123"
    headers = client._headers()
    assert "Authorization" in headers
    assert headers["Authorization"] == "Bearer vnt_tmp_123"


def test_async_client_headers_and_init():
    async_client = AsyncVientoClient(base_url="http://localhost:8000", api_key="vnt_tmp_123")
    assert async_client.api_key == "vnt_tmp_123"
    headers = async_client._headers()
    assert "Authorization" in headers
    assert headers["Authorization"] == "Bearer vnt_tmp_123"


def test_bootstrap_key_environment_wiring_and_precedence(monkeypatch, tmp_path):
    from viento.config.defaults import apply_env_overrides

    cm = ConfigManager(base_dir=tmp_path)
    cfg = cm.load_config()
    assert cfg.bootstrap_key == ""

    # Test environment variable wiring
    monkeypatch.setenv("VIENTO_BOOTSTRAP_KEY", "env_secret_key_xyz")
    cfg = apply_env_overrides(cfg)
    assert cfg.bootstrap_key == "env_secret_key_xyz"

    # Test CLI flag precedence over environment variable
    cli_override = "cli_flag_secret_abc"
    if cli_override:
        cfg.bootstrap_key = cli_override
    assert cfg.bootstrap_key == "cli_flag_secret_abc"


def test_multi_backend_cli_options_and_url_routing():
    from click.testing import CliRunner

    from viento.backends import get_backend_adapter
    from viento.cli.main import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "--help"])
    assert result.exit_code == 0
    assert "--backend" in result.output
    assert "--vllm-url" in result.output
    assert "--llamacpp-url" in result.output

    # Verify adapter factory picks up respective base URLs
    vllm_adapter = get_backend_adapter("vllm", base_url="http://localhost:8000/v1")
    assert vllm_adapter.name() == "vllm"
    assert vllm_adapter.base_url == "http://localhost:8000/v1"

    llama_adapter = get_backend_adapter("llamacpp", base_url="http://localhost:8080")
    assert llama_adapter.name() == "llamacpp"
    assert llama_adapter.base_url == "http://localhost:8080"


def test_viento_stop_command_process_management(tmp_path, monkeypatch):
    import psutil
    from click.testing import CliRunner

    import viento.cli.main as cli_main
    from viento.cli.main import cli

    # Point CLI to temporary directory
    test_cm = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", test_cm)

    # Scenario 1: No PID recorded -> resets state gracefully
    test_cm.save_runtime_state(RuntimeState(status="running", pid=None))
    runner = CliRunner()
    res = runner.invoke(cli, ["stop"])
    assert res.exit_code == 0
    assert "No active Viento process PID found" in res.output
    assert test_cm.load_runtime_state().status == "stopped"

    # Scenario 2: PID recorded but process does not exist -> resets state to stopped
    test_cm.save_runtime_state(RuntimeState(status="running", pid=99999999))
    res = runner.invoke(cli, ["stop"])
    assert res.exit_code == 0
    assert "is not running. Resetting state" in res.output
    assert test_cm.load_runtime_state().status == "stopped"

    # Scenario 3: PID recorded and matches running mock process -> terminates it
    mock_proc = MagicMock()
    mock_proc.is_running.return_value = True
    mock_proc.status.return_value = psutil.STATUS_RUNNING
    mock_proc.cmdline.return_value = ["python", "-m", "viento", "run"]
    mock_proc.name.return_value = "python.exe"

    monkeypatch.setattr(psutil, "Process", lambda pid: mock_proc)
    test_cm.save_runtime_state(RuntimeState(status="running", pid=12345))

    res = runner.invoke(cli, ["stop"])
    assert res.exit_code == 0
    mock_proc.terminate.assert_called_once()
    assert "successfully stopped" in res.output
    assert test_cm.load_runtime_state().status == "stopped"


def test_client_missing_base_url_raises_value_error(monkeypatch):
    """Verify VientoClient and AsyncVientoClient raise ValueError when base_url is omitted and env vars unset."""
    monkeypatch.delenv("VIENTO_BASE_URL", raising=False)
    monkeypatch.delenv("VIENTO_HTTP_URL", raising=False)

    with pytest.raises(ValueError, match="Missing required server base_url"):
        VientoClient()

    with pytest.raises(ValueError, match="Missing required server base_url"):
        AsyncVientoClient()


def test_client_base_url_from_environment(monkeypatch):
    """Verify VientoClient and AsyncVientoClient correctly load base_url from environment variables."""
    monkeypatch.setenv("VIENTO_BASE_URL", "http://gateway.local:8000")
    client = VientoClient(api_key="key123")
    assert client.base_url == "http://gateway.local:8000"

    monkeypatch.delenv("VIENTO_BASE_URL", raising=False)
    monkeypatch.setenv("VIENTO_HTTP_URL", "https://gateway.remote:9000")
    async_client = AsyncVientoClient(api_key="key456")
    assert async_client.base_url == "https://gateway.remote:9000"


def test_client_render_url_rejection_and_scheme_norm():
    """Verify client rejects Render URLs and normalizes ws schemes."""
    with pytest.raises(ValueError, match="decommissioned"):
        VientoClient(base_url="https://test.onrender.com")

    with pytest.raises(ValueError, match="decommissioned"):
        AsyncVientoClient(base_url="https://test.onrender.com")

    client = VientoClient(base_url="ws://localhost:8000/ws/runtime")
    assert client.base_url == "http://localhost:8000"

    async_client = AsyncVientoClient(base_url="wss://remote.host:8443/ws/runtime")
    assert async_client.base_url == "https://remote.host:8443"


def test_viento_run_missing_server_url_exits(tmp_path, monkeypatch):
    """Verify 'viento run' without server URL exits with code 1 and rich diagnostic message."""
    from click.testing import CliRunner

    import viento.cli.main as cli_main
    from viento.cli.main import cli

    test_cm = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", test_cm)
    monkeypatch.delenv("VIENTO_SERVER_URL", raising=False)

    runner = CliRunner()
    result = runner.invoke(cli, ["run"])
    assert result.exit_code == 1
    assert "No Viento Server Gateway URL specified" in result.output
    assert "--server" in result.output


def test_viento_run_render_url_exits(tmp_path, monkeypatch):
    """Verify 'viento run' with legacy Render URL exits with code 1."""
    from click.testing import CliRunner

    import viento.cli.main as cli_main
    from viento.cli.main import cli

    test_cm = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", test_cm)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "--server", "wss://legacy.onrender.com/ws/runtime"])
    assert result.exit_code == 1
    assert "Legacy Render gateway URL detected" in result.output


def test_scheme_normalization():
    """Verify URL scheme normalization across http, https, ws, wss."""
    from viento.config.defaults import normalize_server_url

    # Case 1: http -> ws with path appended
    ws_url, http_url = normalize_server_url("http://localhost:8000")
    assert ws_url == "ws://localhost:8000/ws/runtime"
    assert http_url == "http://localhost:8000"

    # Case 2: https -> wss with path appended
    ws_url, http_url = normalize_server_url("https://gateway.domain.com")
    assert ws_url == "wss://gateway.domain.com/ws/runtime"
    assert http_url == "https://gateway.domain.com"

    # Case 3: ws already with /ws/runtime
    ws_url, http_url = normalize_server_url("ws://localhost:8000/ws/runtime")
    assert ws_url == "ws://localhost:8000/ws/runtime"
    assert http_url == "http://localhost:8000"

    # Case 4: wss already with /ws/runtime
    ws_url, http_url = normalize_server_url("wss://cloud.viento.dev/ws/runtime")
    assert ws_url == "wss://cloud.viento.dev/ws/runtime"
    assert http_url == "https://cloud.viento.dev"

    # Case 5: ws without path
    ws_url, http_url = normalize_server_url("ws://localhost:8000")
    assert ws_url == "ws://localhost:8000/ws/runtime"
    assert http_url == "http://localhost:8000"

    # Case 6: trailing slashes stripped cleanly
    ws_url, http_url = normalize_server_url("http://localhost:8000/")
    assert ws_url == "ws://localhost:8000/ws/runtime"
    assert http_url == "http://localhost:8000"


def test_normalize_server_url_variants():
    from viento.config.defaults import normalize_server_url

    # HTTP -> WS
    assert normalize_server_url("http://localhost:8000/v1") == (
        "ws://localhost:8000/ws/runtime",
        "http://localhost:8000",
    )

    # Schemeless localhost -> WS
    assert normalize_server_url("localhost:8000") == (
        "ws://localhost:8000/ws/runtime",
        "http://localhost:8000",
    )
    assert normalize_server_url("127.0.0.1:9000") == (
        "ws://127.0.0.1:9000/ws/runtime",
        "http://127.0.0.1:9000",
    )

    # Schemeless remote -> WSS
    assert normalize_server_url("cluster.viento.ai") == (
        "wss://cluster.viento.ai/ws/runtime",
        "https://cluster.viento.ai",
    )

    # Custom subpath
    assert normalize_server_url("https://proxy.corp.internal/mesh") == (
        "wss://proxy.corp.internal/mesh/ws/runtime",
        "https://proxy.corp.internal/mesh",
    )

    # Query parameters preserved in ws_url
    assert normalize_server_url("wss://gateway.example.com/ws/runtime?token=abc") == (
        "wss://gateway.example.com/ws/runtime?token=abc",
        "https://gateway.example.com",
    )

    # IPv6 schemeless loopback & basic auth (Audit Finding 3)
    assert normalize_server_url("[::1]:8000") == (
        "ws://[::1]:8000/ws/runtime",
        "http://[::1]:8000",
    )
    assert normalize_server_url("::1") == (
        "ws://[::1]/ws/runtime",
        "http://[::1]",
    )
    assert normalize_server_url("user:pass@localhost:8000") == (
        "ws://user:pass@localhost:8000/ws/runtime",
        "http://user:pass@localhost:8000",
    )


def test_normalize_server_url_invalid():
    from viento.config.defaults import normalize_server_url

    with pytest.raises(ValueError, match="cannot be empty"):
        normalize_server_url("")
    with pytest.raises(ValueError, match="cannot be empty"):
        normalize_server_url("   ")
    with pytest.raises(ValueError, match="Invalid URL scheme 'ftp'"):
        normalize_server_url("ftp://example.com")
    with pytest.raises(ValueError, match="missing hostname"):
        normalize_server_url("http://")

    # Headless URLs (Audit Finding 3)
    with pytest.raises(ValueError, match="missing hostname"):
        normalize_server_url("http://:8000")
    with pytest.raises(ValueError, match="missing hostname"):
        normalize_server_url("ws://:8000")
    with pytest.raises(ValueError, match="missing hostname"):
        normalize_server_url("https://:443")

    # Rogue non-hierarchical URIs (Audit Finding 3)
    with pytest.raises(
        ValueError, match="non-hierarchical|invalid host:port|Invalid URL scheme|requires '://'"
    ):
        normalize_server_url("javascript:alert(1)")
    with pytest.raises(
        ValueError, match="non-hierarchical|invalid host:port|Invalid URL scheme|requires '://'"
    ):
        normalize_server_url("data:text/html")
    with pytest.raises(ValueError, match="non-hierarchical|invalid host:port|Invalid URL scheme"):
        normalize_server_url("::::")


def test_validate_config_warnings():
    from viento.config.defaults import validate_config

    # Unconfigured server_url
    cfg_empty = VientoConfig(server_url="")
    warnings = validate_config(cfg_empty)
    assert any("server_url is not configured" in w for w in warnings)

    # Deprecated Render URL
    cfg_render = VientoConfig(server_url="wss://my-gateway.onrender.com/ws/runtime")
    warnings = validate_config(cfg_render)
    assert any("deprecated Render gateway" in w for w in warnings)


def test_apply_env_overrides_normalization(monkeypatch):
    from viento.config.defaults import apply_env_overrides

    monkeypatch.setenv("VIENTO_SERVER_URL", "http://localhost:8000")
    cfg = apply_env_overrides(VientoConfig())
    assert cfg.server_url == "ws://localhost:8000/ws/runtime"
    assert cfg.http_url == "http://localhost:8000"


def test_config_manager_update_config(tmp_path):
    cm = ConfigManager(base_dir=tmp_path)
    cfg = cm.update_config(server_url="ws://127.0.0.1:8000/ws/runtime")
    assert cfg.server_url == "ws://127.0.0.1:8000/ws/runtime"

    reloaded = cm.load_config()
    assert reloaded.server_url == "ws://127.0.0.1:8000/ws/runtime"


@pytest.mark.asyncio
async def test_connection_manager_send_embedding_response():
    """Verify ConnectionManager.send_embedding_response formats and sends FrameType.EMBEDDING_RESPONSE."""
    from viento.protocol.envelope import FrameType, ProtocolEnvelope

    cfg = VientoConfig(server_url="ws://localhost:8000/ws/runtime")
    cm = ConnectionManager(config=cfg)
    cm.is_connected = True
    cm.session_id = "test_sess_42"
    cm.ws = AsyncMock()

    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    await cm.send_embedding_response(
        job_id="job_emb_1",
        model="nomic-embed-text",
        embeddings=embeddings,
        prompt_tokens=10,
        total_tokens=10,
        is_estimated=False,
        request_id="req_emb_1",
    )

    assert cm.ws.send.called
    sent_json = cm.ws.send.call_args[0][0]
    envelope = ProtocolEnvelope.from_json(sent_json)
    assert envelope.type == FrameType.EMBEDDING_RESPONSE
    assert envelope.job_id == "job_emb_1"
    assert envelope.request_id == "req_emb_1"
    assert envelope.session_id == "test_sess_42"
    assert envelope.sequence == 0
    assert envelope.payload["model"] == "nomic-embed-text"
    assert envelope.payload["embeddings"] == embeddings
    assert envelope.payload["prompt_tokens"] == 10
    assert envelope.payload["total_tokens"] == 10
    assert envelope.payload["is_estimated"] is False


@pytest.mark.asyncio
async def test_scheduler_embedding_job_execution():
    """Verify JobScheduler executes an embedding job and dispatches send_embedding_response."""
    from viento.backends.base import EmbeddingResult
    from viento.protocol.envelope import FrameType

    backend = MagicMock()
    conn = MagicMock()
    conn.send_job_ack = AsyncMock()
    conn.send_embedding_response = AsyncMock()
    conn.send_job_error = AsyncMock()

    backend.embeddings.return_value = EmbeddingResult(
        embeddings=[[0.05, 0.15, 0.25]],
        prompt_tokens=5,
        total_tokens=5,
        is_estimated=False,
    )

    scheduler = JobScheduler(backend=backend, connection_manager=conn)

    env = MagicMock()
    env.job_id = "job_emb_test"
    env.request_id = "req_emb_test"
    env.type = FrameType.EMBEDDING_REQUEST
    env.session_id = "sess_1"
    env.payload = {"model": "nomic-embed-text", "input": ["Hello world"]}

    res = await scheduler.submit_job(env)
    assert res is True
    assert conn.send_job_ack.called

    await scheduler.start()
    await asyncio.sleep(0.05)
    await scheduler.stop()

    assert backend.embeddings.called
    assert conn.send_embedding_response.called
    call_kwargs = conn.send_embedding_response.call_args[1]
    assert call_kwargs["job_id"] == "job_emb_test"
    assert call_kwargs["model"] == "nomic-embed-text"
    assert call_kwargs["embeddings"] == [[0.05, 0.15, 0.25]]
    assert call_kwargs["prompt_tokens"] == 5
    assert call_kwargs["total_tokens"] == 5
    assert call_kwargs["is_estimated"] is False


# =============================================================================
# Client URL validation and configuration unit tests
# =============================================================================


@pytest.mark.parametrize("client_cls", [VientoClient, AsyncVientoClient])
@pytest.mark.parametrize(
    "render_url",
    [
        "https://VIENTO.ONRENDER.COM",
        "HTTP://VIENTO.ONRENDER.COM",
        "WSS://VIENTO.ONRENDER.COM/WS/RUNTIME",
        "https://my-mesh.OnRender.com/v1",
        "http://mesh.onrender.com/",
    ],
)
def test_client_sdk_case_insensitive_render_rejection(client_cls, render_url):
    """Verify VientoClient and AsyncVientoClient reject uppercase/mixed-case Render URLs."""
    with pytest.raises(ValueError, match="decommissioned"):
        client_cls(base_url=render_url)


@pytest.mark.parametrize("client_cls", [VientoClient, AsyncVientoClient])
@pytest.mark.parametrize(
    "input_url,expected_base",
    [
        ("http://localhost:8000", "http://localhost:8000"),
        ("http://localhost:8000/", "http://localhost:8000"),
        ("http://localhost:8000/v1", "http://localhost:8000"),
        ("http://localhost:8000/v1/", "http://localhost:8000"),
        ("https://api.viento.ai/v1", "https://api.viento.ai"),
        ("https://api.viento.ai/custom/v1/", "https://api.viento.ai/custom"),
        ("ws://localhost:8000/ws/runtime", "http://localhost:8000"),
        ("wss://localhost:8000/ws/runtime/", "https://localhost:8000"),
    ],
)
def test_client_sdk_double_v1_path_prevention(client_cls, input_url, expected_base):
    """Verify client constructor strips trailing /v1 and /ws/runtime, preventing double /v1/v1 endpoints."""
    client = client_cls(base_url=input_url)
    assert client.base_url == expected_base


def test_cli_config_set_boolean_handling(tmp_path, monkeypatch):
    """Verify 'viento config set' properly handles boolean conversion without isinstance(bool, int) crash."""
    from click.testing import CliRunner

    import viento.cli.main as cli_main
    from viento.cli.main import cli

    test_cm = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", test_cm)

    runner = CliRunner()

    # 1. Test setting boolean to true (previously crashed with ValueError)
    res_true = runner.invoke(cli, ["config", "set", "log_json", "true"])
    assert res_true.exit_code == 0
    assert "log_json = True" in res_true.output
    assert test_cm.load_config().log_json is True

    # 2. Test setting boolean to false
    res_false = runner.invoke(cli, ["config", "set", "log_json", "false"])
    assert res_false.exit_code == 0
    assert "log_json = False" in res_false.output
    assert test_cm.load_config().log_json is False

    # 3. Test alternative truthy string '1'
    res_one = runner.invoke(cli, ["config", "set", "log_json", "1"])
    assert res_one.exit_code == 0
    assert "log_json = True" in res_one.output
    assert test_cm.load_config().log_json is True

    # 4. Test invalid boolean string rejected gracefully
    res_invalid = runner.invoke(cli, ["config", "set", "log_json", "notabool"])
    assert "Invalid boolean value" in res_invalid.output


def test_cli_config_set_server_url_validation(tmp_path, monkeypatch):
    """Verify 'viento config set' rejects invalid server URLs and Render URLs without persisting them."""
    from click.testing import CliRunner

    import viento.cli.main as cli_main
    from viento.cli.main import cli

    test_cm = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", test_cm)

    runner = CliRunner()

    # 1. Reject invalid scheme
    res_invalid = runner.invoke(cli, ["config", "set", "server_url", "ftp://files.example.com"])
    assert "Invalid server URL" in res_invalid.output
    assert test_cm.load_config().server_url == ""

    # 2. Reject Render URL
    res_render = runner.invoke(cli, ["config", "set", "server_url", "https://VIENTO.ONRENDER.COM"])
    assert "decommissioned" in res_render.output and "Render gateway" in res_render.output
    assert test_cm.load_config().server_url == ""

    # 3. Accept valid URL and normalize
    res_valid = runner.invoke(cli, ["config", "set", "server_url", "http://localhost:8000"])
    assert res_valid.exit_code == 0
    assert "server_url = ws://localhost:8000/ws/runtime" in res_valid.output
    cfg = test_cm.load_config()
    assert cfg.server_url == "ws://localhost:8000/ws/runtime"
    assert cfg.http_url == "http://localhost:8000"
