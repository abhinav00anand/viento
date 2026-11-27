"""
Adversarial Edge-Case Test Suite.

Authored by: (Adversarial Critic & Domain Specialist)
Mission: Empirically challenge CLI `viento run`, `viento init`, `viento doctor`,
and Client SDK (`VientoClient`, `AsyncVientoClient`) against rogue inputs,
boundary conditions, exception leakage, scheme normalizations, and exit codes.
"""

import os
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import viento.cli.main as cli_main
from viento.cli.main import cli
from viento.client.client import AsyncVientoClient, VientoClient
from viento.config.defaults import apply_env_overrides, normalize_server_url, validate_config
from viento.config.loader import ConfigManager, VientoConfig

# =============================================================================
# Challenge Area 1: CLI `viento run` Missing Server URL & Rogue Flags
# =============================================================================


class TestAdversarialCliRunMissingServer:
    """Stress-test CLI `viento run` when server URL is missing or malformed."""

    def test_run_missing_server_clean_env_exits_code_1(self, tmp_path, monkeypatch):
        """CLI `viento run` without any server configuration must exit with code 1."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        for k in list(os.environ.keys()):
            if k.startswith("VIENTO_"):
                monkeypatch.delenv(k, raising=False)

        with patch(
            "asyncio.run",
            side_effect=AssertionError("asyncio.run was invoked! Network call leaked"),
        ):
            runner = CliRunner()
            result = runner.invoke(cli, ["run"])

        assert (
            result.exit_code == 1
        ), f"Expected exit code 1, got {result.exit_code}. Output: {result.output}"
        assert "No Viento Server Gateway URL specified" in result.output
        assert "viento run --server" in result.output

    def test_run_server_empty_string_flag_exits_code_1(self, tmp_path, monkeypatch):
        """CLI `viento run --server ""` must exit with code 1."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        for k in list(os.environ.keys()):
            if k.startswith("VIENTO_"):
                monkeypatch.delenv(k, raising=False)

        with patch("asyncio.run", side_effect=AssertionError("asyncio.run was invoked!")):
            runner = CliRunner()
            result = runner.invoke(cli, ["run", "--server", ""])

        assert result.exit_code == 1, f"Expected exit code 1, got {result.exit_code}"
        assert "No Viento Server Gateway URL specified" in result.output

    def test_run_server_whitespace_only_flag_exits_code_1(self, tmp_path, monkeypatch):
        """CLI `viento run --server "   "` must exit with code 1 and not crash."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        for k in list(os.environ.keys()):
            if k.startswith("VIENTO_"):
                monkeypatch.delenv(k, raising=False)

        with patch("asyncio.run", side_effect=AssertionError("asyncio.run was invoked!")):
            runner = CliRunner()
            result = runner.invoke(cli, ["run", "--server", "   "])

        assert result.exit_code == 1, f"Expected exit code 1, got {result.exit_code}"
        assert (
            "Invalid server URL" in result.output or "No Viento Server Gateway URL" in result.output
        )

    def test_run_server_whitespace_env_var_exits_code_1(self, tmp_path, monkeypatch):
        """CLI `viento run` with VIENTO_SERVER_URL="  " must exit with code 1."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        monkeypatch.setenv("VIENTO_SERVER_URL", "   ")

        with patch("asyncio.run", side_effect=AssertionError("asyncio.run was invoked!")):
            runner = CliRunner()
            result = runner.invoke(cli, ["run"])

        assert result.exit_code == 1, f"Expected exit code 1, got {result.exit_code}"

    def test_run_zero_network_calls_when_server_missing(self, tmp_path, monkeypatch):
        """Zero socket/network calls must be attempted when server URL is missing."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        for k in list(os.environ.keys()):
            if k.startswith("VIENTO_"):
                monkeypatch.delenv(k, raising=False)

        mock_socket = MagicMock(side_effect=AssertionError("Socket call attempted!"))
        mock_httpx = MagicMock(side_effect=AssertionError("HTTP call attempted!"))

        with patch("socket.socket", mock_socket), patch("httpx.Client", mock_httpx):
            runner = CliRunner()
            result = runner.invoke(cli, ["run"])

        assert result.exit_code == 1
        assert not mock_socket.called
        assert not mock_httpx.called


# =============================================================================
# Challenge Area 2: CLI `viento run` Legacy Render URL Interception
# =============================================================================


class TestAdversarialCliRunRenderRejection:
    """Stress-test CLI rejection of legacy Render URLs under varied formats."""

    @pytest.mark.parametrize(
        "render_url",
        [
            "https://viento.onrender.com",
            "http://viento.onrender.com",
            "wss://viento.onrender.com/ws/runtime",
            "ws://viento.onrender.com/ws/runtime",
            "https://custom-gateway.onrender.com",
            "https://VIENTO.ONRENDER.COM",
            "WSS://VIENTO.ONRENDER.COM/WS/RUNTIME",
            "https://viento.onrender.com/v1",
        ],
    )
    def test_run_render_url_in_flag_exits_code_1_with_decommission_notice(
        self, tmp_path, monkeypatch, render_url
    ):
        """Passing any onrender.com URL via --server must exit 1 with decommission message."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)

        with patch("asyncio.run", side_effect=AssertionError("asyncio.run was invoked!")):
            runner = CliRunner()
            result = runner.invoke(cli, ["run", "--server", render_url])

        assert result.exit_code == 1
        assert (
            "Decommissioned Gateway URL" in result.output
            or "Legacy Render gateway" in result.output
        )
        assert "decommissioned" in result.output.lower()

    def test_run_render_url_in_env_var_exits_code_1(self, tmp_path, monkeypatch):
        """Configuring onrender.com in VIENTO_SERVER_URL must exit 1 with decommission message."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        monkeypatch.setenv("VIENTO_SERVER_URL", "wss://legacy-node.onrender.com/ws/runtime")

        with patch("asyncio.run", side_effect=AssertionError("asyncio.run was invoked!")):
            runner = CliRunner()
            result = runner.invoke(cli, ["run"])

        assert result.exit_code == 1
        assert (
            "Decommissioned Gateway URL" in result.output
            or "Legacy Render gateway" in result.output
        )

    def test_run_render_url_in_config_file_exits_code_1(self, tmp_path, monkeypatch):
        """Having onrender.com stored in ~/.viento/config.toml must exit 1 when run is called."""
        test_cm = ConfigManager(base_dir=tmp_path)
        test_cm.save_config(VientoConfig(server_url="wss://saved.onrender.com/ws/runtime"))
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        for k in list(os.environ.keys()):
            if k.startswith("VIENTO_"):
                monkeypatch.delenv(k, raising=False)

        with patch("asyncio.run", side_effect=AssertionError("asyncio.run was invoked!")):
            runner = CliRunner()
            result = runner.invoke(cli, ["run"])

        assert result.exit_code == 1
        assert (
            "Decommissioned Gateway URL" in result.output
            or "Legacy Render gateway" in result.output
        )


# =============================================================================
# Challenge Area 3: CLI `viento run` Invalid Schemes & Malformed Inputs
# =============================================================================


class TestAdversarialCliRunInvalidSchemes:
    """Stress-test CLI with rogue/invalid schemes and malformed syntax."""

    @pytest.mark.parametrize(
        "invalid_server",
        [
            "ftp://files.example.com",
            "file:///etc/shadow",
            "gopher://old.internet.org",
            "tcp://127.0.0.1:8000",
            "ssh://root@gateway:22",
            "http://",
            "https://",
            "ws://",
            "wss://",
            "://missing-scheme",
            "http:///no-host",
        ],
    )
    def test_run_invalid_scheme_exits_code_1_no_traceback(
        self, tmp_path, monkeypatch, invalid_server
    ):
        """CLI `viento run --server <invalid>` must exit code 1 with clean error panel, never an unhandled traceback."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)

        with patch("asyncio.run", side_effect=AssertionError("asyncio.run was invoked!")):
            runner = CliRunner()
            result = runner.invoke(cli, ["run", "--server", invalid_server])

        assert result.exit_code == 1
        assert "Traceback (most recent call last)" not in result.output
        assert (
            "Error: Invalid server URL" in result.output
            or "Error: No Viento Server Gateway" in result.output
        )


# =============================================================================
# Challenge Area 4: CLI `viento doctor` Robustness Under Stress
# =============================================================================


class TestAdversarialCliDoctor:
    """Stress-test CLI `viento doctor` under unconfigured and hostile network states."""

    def test_doctor_unconfigured_urls_does_not_crash(self, tmp_path, monkeypatch):
        """When server_url and http_url are completely unconfigured, doctor must not crash with UnsupportedProtocol."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        for k in list(os.environ.keys()):
            if k.startswith("VIENTO_"):
                monkeypatch.delenv(k, raising=False)

        runner = CliRunner()
        result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "UNCONFIGURED" in result.output
        assert "VIENTO_SERVER_URL" in result.output
        assert "Traceback" not in result.output

    def test_doctor_render_url_reported_as_unconfigured(self, tmp_path, monkeypatch):
        """When http_url points to onrender.com, doctor must report UNCONFIGURED instead of attempting connection."""
        test_cm = ConfigManager(base_dir=tmp_path)
        test_cm.save_config(VientoConfig(http_url="https://viento.onrender.com"))
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)

        with patch("httpx.Client") as mock_client:
            runner = CliRunner()
            result = runner.invoke(cli, ["doctor"])

        assert result.exit_code == 0
        assert "UNCONFIGURED" in result.output
        # httpx should not have attempted to reach onrender
        for call in mock_client.mock_calls:
            assert "onrender" not in str(call)

    def test_doctor_unreachable_server_handled_gracefully(self, tmp_path, monkeypatch):
        """When configured gateway is unreachable or offline, doctor reports FAIL without crashing."""
        test_cm = ConfigManager(base_dir=tmp_path)
        test_cm.save_config(
            VientoConfig(
                server_url="ws://127.0.0.1:59999/ws/runtime", http_url="http://127.0.0.1:59999"
            )
        )
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)

        runner = CliRunner()
        result = runner.invoke(cli, ["doctor"])
        assert result.exit_code == 0
        assert "Cannot connect to cloud" in result.output or "FAIL" in result.output
        assert "Traceback" not in result.output


# =============================================================================
# Challenge Area 5: CLI `viento init` and Config Management
# =============================================================================


class TestAdversarialCliInitAndConfig:
    """Stress-test CLI `viento init` and `viento config` commands."""

    def test_init_fresh_creates_valid_toml_without_render(self, tmp_path, monkeypatch):
        """`viento init` in empty directory creates valid TOML with no Render URLs."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)

        runner = CliRunner()
        result = runner.invoke(cli, ["init"])
        assert result.exit_code == 0
        assert "VIENTO INITIALIZED SUCCESSFULLY" in result.output
        assert "not configured" in result.output.lower()

        cfg_file = test_cm.config_file
        assert cfg_file.exists()
        content = cfg_file.read_text(encoding="utf-8")
        assert "onrender.com" not in content.lower()

        # Verify TOML can be loaded back cleanly
        loaded = test_cm.load_config()
        assert loaded.server_url == ""
        assert loaded.http_url == ""

    def test_init_existing_warns_without_force(self, tmp_path, monkeypatch):
        """`viento init` on existing config does not overwrite unless --force is given."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        test_cm.save_config(VientoConfig(server_url="ws://custom:8000/ws/runtime"))

        runner = CliRunner()
        result = runner.invoke(cli, ["init"])
        assert result.exit_code == 0
        assert "Viento configuration already initialized" in result.output
        assert test_cm.load_config().server_url == "ws://custom:8000/ws/runtime"

    def test_init_force_overwrites_existing(self, tmp_path, monkeypatch):
        """`viento init --force` overwrites existing config cleanly."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)
        test_cm.save_config(VientoConfig(server_url="ws://old:8000/ws/runtime"))

        runner = CliRunner()
        result = runner.invoke(cli, ["init", "--force"])
        assert result.exit_code == 0
        assert "VIENTO INITIALIZED SUCCESSFULLY" in result.output
        assert test_cm.load_config().server_url == ""

    def test_config_set_and_get_lifecycle(self, tmp_path, monkeypatch):
        """`viento config set` updates values and persists them without AttributeError."""
        test_cm = ConfigManager(base_dir=tmp_path)
        monkeypatch.setattr(cli_main, "config_mgr", test_cm)

        runner = CliRunner()
        res_set = runner.invoke(cli, ["config", "set", "server_url", "http://localhost:8000"])
        assert res_set.exit_code == 0
        assert "server_url = ws://localhost:8000/ws/runtime" in res_set.output

        res_get = runner.invoke(cli, ["config", "get", "server_url"])
        assert res_get.exit_code == 0
        assert "ws://localhost:8000/ws/runtime" in res_get.output

        res_get_http = runner.invoke(cli, ["config", "get", "http_url"])
        assert res_get_http.exit_code == 0
        assert "http://localhost:8000" in res_get_http.output


# =============================================================================
# Challenge Area 6: Client SDK Initialization & ValueError Guards
# =============================================================================


class TestAdversarialClientSDK:
    """Stress-test `VientoClient` and `AsyncVientoClient` initialization guards and scheme normalizations."""

    @pytest.mark.parametrize("client_cls", [VientoClient, AsyncVientoClient])
    def test_client_missing_base_url_raises_value_error(self, monkeypatch, client_cls):
        """Both clients must raise ValueError when base_url is None, empty, or whitespace."""
        monkeypatch.delenv("VIENTO_BASE_URL", raising=False)
        monkeypatch.delenv("VIENTO_HTTP_URL", raising=False)

        with pytest.raises(ValueError, match="Missing required server base_url"):
            client_cls()

        with pytest.raises(ValueError, match="Missing required server base_url"):
            client_cls(base_url="")

        with pytest.raises(ValueError, match="Missing required server base_url"):
            client_cls(base_url="   ")

    @pytest.mark.parametrize("client_cls", [VientoClient, AsyncVientoClient])
    @pytest.mark.parametrize(
        "render_url",
        [
            "https://viento.onrender.com",
            "http://viento.onrender.com",
            "wss://viento.onrender.com/ws/runtime",
            "https://my-mesh.onrender.com/v1",
            "https://gateway.onrender.com/",
        ],
    )
    def test_client_render_url_raises_value_error(self, client_cls, render_url):
        """Both clients must raise ValueError with decommission notice when given onrender.com."""
        with pytest.raises(ValueError, match="decommissioned"):
            client_cls(base_url=render_url)

    @pytest.mark.parametrize("client_cls", [VientoClient, AsyncVientoClient])
    def test_client_env_var_precedence_and_fallback(self, monkeypatch, client_cls):
        """Test VIENTO_BASE_URL and VIENTO_HTTP_URL precedence."""
        monkeypatch.delenv("VIENTO_BASE_URL", raising=False)
        monkeypatch.delenv("VIENTO_HTTP_URL", raising=False)

        monkeypatch.setenv("VIENTO_HTTP_URL", "http://fallback.local:8000")
        c1 = client_cls()
        assert c1.base_url == "http://fallback.local:8000"

        monkeypatch.setenv("VIENTO_BASE_URL", "http://primary.local:8000")
        c2 = client_cls()
        assert c2.base_url == "http://primary.local:8000"

        c3 = client_cls(base_url="http://explicit.local:9000")
        assert c3.base_url == "http://explicit.local:9000"

    @pytest.mark.parametrize("client_cls", [VientoClient, AsyncVientoClient])
    def test_client_scheme_normalizations(self, client_cls):
        """Client must normalize ws:// -> http:// and wss:// -> https://, stripping /ws/runtime."""
        c1 = client_cls(base_url="ws://127.0.0.1:8000/ws/runtime")
        assert c1.base_url == "http://127.0.0.1:8000"

        c2 = client_cls(base_url="wss://gateway.domain:8443/ws/runtime")
        assert c2.base_url == "https://gateway.domain:8443"

        c3 = client_cls(base_url="ws://localhost:8000")
        assert c3.base_url == "http://localhost:8000"

        c4 = client_cls(base_url="wss://cloud.mesh.ai")
        assert c4.base_url == "https://cloud.mesh.ai"

        c5 = client_cls(base_url="http://localhost:8000/")
        assert c5.base_url == "http://localhost:8000"


# =============================================================================
# Challenge Area 7: `normalize_server_url` Deep Boundary Testing
# =============================================================================


class TestAdversarialNormalizeServerURL:
    """Stress-test `normalize_server_url` with boundary conditions, IPv6, and malformed inputs."""

    def test_ipv6_bracketed_with_scheme(self):
        """IPv6 bracketed notation with scheme must be normalized."""
        ws, http = normalize_server_url("http://[::1]:8000")
        assert ws == "ws://[::1]:8000/ws/runtime"
        assert http == "http://[::1]:8000"

        ws2, http2 = normalize_server_url("https://[2001:db8::1]:9000/mesh")
        assert ws2 == "wss://[2001:db8::1]:9000/mesh/ws/runtime"
        assert http2 == "https://[2001:db8::1]:9000/mesh"

    def test_query_parameter_preservation(self):
        """Query parameters must be preserved in ws_url and stripped from http_url."""
        ws, http = normalize_server_url("ws://gateway.org:8000/ws/runtime?auth=secret&node=1")
        assert ws == "ws://gateway.org:8000/ws/runtime?auth=secret&node=1"
        assert http == "http://gateway.org:8000"

    def test_no_duplicate_ws_runtime_paths(self):
        """Repeatedly normalizing a normalized URL must be idempotent."""
        ws1, http1 = normalize_server_url("http://localhost:8000")
        assert ws1 == "ws://localhost:8000/ws/runtime"

        ws2, http2 = normalize_server_url(ws1)
        assert ws2 == "ws://localhost:8000/ws/runtime"
        assert http2 == "http://localhost:8000"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            None,
            12345,
            "ftp://host.com",
            "file:///etc/hosts",
            "http://",
            "https://",
            "http:///no-host",
        ],
    )
    def test_invalid_urls_raise_value_error(self, bad_url):
        """Any invalid scheme, missing host, or non-string must raise ValueError."""
        with pytest.raises(ValueError):
            normalize_server_url(bad_url)  # type: ignore


# =============================================================================
# Challenge Area 8: Config Validation & Env Overrides
# =============================================================================


class TestAdversarialConfigValidation:
    """Stress-test `validate_config` and `apply_env_overrides`."""

    def test_validate_config_detects_empty_and_render_urls(self):
        """`validate_config` must emit distinct warnings for unconfigured and Render URLs."""
        cfg_empty = VientoConfig(server_url="")
        warnings = validate_config(cfg_empty)
        assert any("server_url is not configured" in w for w in warnings)

        cfg_render = VientoConfig(server_url="wss://mesh.onrender.com/ws/runtime")
        warnings_render = validate_config(cfg_render)
        assert any("deprecated Render gateway" in w for w in warnings_render)

        cfg_http = VientoConfig(server_url="http://localhost:8000")
        warnings_http = validate_config(cfg_http)
        assert any("should start with 'wss://'" in w for w in warnings_http)

    def test_apply_env_overrides_type_safety(self, monkeypatch):
        """Corrupt or non-integer env vars must not crash `apply_env_overrides`."""
        monkeypatch.setenv("VIENTO_MAX_CONCURRENCY", "not_a_number")
        cfg = VientoConfig()
        updated = apply_env_overrides(cfg)
        assert updated.max_concurrency == 2


# =============================================================================
# Edge-case regressions and boundary conditions
# (Documented as reproducible findings)
# =============================================================================


class TestEmpiricalChallengerDefectReproducers:
    """Empirical reproduction of defects uncovered during adversarial challenge."""

    def test_defect_1_client_render_url_case_sensitivity(self):
        """DEFECT 1 (FIXED): VientoClient and AsyncVientoClient reject uppercase/mixed-case Render URLs."""
        uppercase_url = "https://VIENTO.ONRENDER.COM"
        with pytest.raises(ValueError, match="decommissioned"):
            VientoClient(base_url=uppercase_url)

        with pytest.raises(ValueError, match="decommissioned"):
            AsyncVientoClient(base_url=uppercase_url)

    def test_defect_2_normalize_server_url_missing_hostname_bypass(self):
        """DEFECT 2 (FIXED): normalize_server_url('http://:8000') rejects port without hostname."""
        with pytest.raises(ValueError, match="missing hostname"):
            normalize_server_url("http://:8000")

    def test_defect_3_schemeless_ipv6_misclassified_as_remote(self):
        """DEFECT 3 (FIXED): normalize_server_url('[::1]:8000') correctly classified as local ws://."""
        ws, http = normalize_server_url("[::1]:8000")
        assert ws == "ws://[::1]:8000/ws/runtime"
        assert http == "http://[::1]:8000"

    def test_defect_4_non_http_ws_schemes_without_slashes_treated_as_hosts(self):
        """DEFECT 4 (FIXED): normalize_server_url('javascript:alert(1)') rejected as non-hierarchical URI."""
        with pytest.raises(ValueError, match="non-hierarchical|invalid host:port|requires '://'"):
            normalize_server_url("javascript:alert(1)")
