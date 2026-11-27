"""
Health and readiness probe validation suite.
Empirical verification of URL sanitization, Render gateway rejection,
path normalization, and CLI configuration type safety.
"""

import pytest
from click.testing import CliRunner

import viento.cli.main as cli_main
from viento.cli.main import cli
from viento.client.client import AsyncVientoClient, VientoClient
from viento.config.defaults import normalize_server_url, validate_config
from viento.config.loader import ConfigManager, VientoConfig
from viento.config.loader import normalize_server_url as loader_normalize_server_url

# =============================================================================
# 1. Export Parity Probe
# =============================================================================


def test_normalize_server_url_export_parity():
    """Ensure normalize_server_url exported from loader matches defaults implementation."""
    assert loader_normalize_server_url is normalize_server_url
    ws, http = loader_normalize_server_url("http://localhost:8000")
    assert ws == "ws://localhost:8000/ws/runtime"
    assert http == "http://localhost:8000"


# =============================================================================
# 2. Case Variants & Bypasses of onrender.com
# =============================================================================


@pytest.mark.parametrize(
    "render_variant",
    [
        "https://VIENTO.ONRENDER.COM",
        "HTTP://VIENTO.ONRENDER.COM",
        "https://vIeNtO.OnReNdEr.CoM",
        "WSS://VIENTO.ONRENDER.COM/WS/RUNTIME",
        "ws://viento.onrender.com/ws/runtime",
        "https://subdomain.onrender.com/v1",
        "https://mesh-test.ONRENDER.COM/v1/",
        "http://cluster.onrender.com:443/ws/runtime",
        "https://VIENTO.ONRENDER.COM.",  # FQDN with trailing dot
    ],
)
def test_render_url_case_variants_rejected_in_sdk_clients(render_variant):
    """SDK clients must reject all case permutations and subdomains of onrender.com."""
    with pytest.raises(ValueError, match="decommissioned Render gateway"):
        VientoClient(base_url=render_variant)

    with pytest.raises(ValueError, match="decommissioned Render gateway"):
        AsyncVientoClient(base_url=render_variant)


@pytest.mark.parametrize(
    "render_variant",
    [
        "https://VIENTO.ONRENDER.COM",
        "wss://VIENTO.ONRENDER.COM/ws/runtime",
        "https://vIeNtO.OnReNdEr.CoM",
        "http://test.ONRENDER.COM",
    ],
)
def test_render_url_case_variants_rejected_in_cli_run(render_variant):
    """CLI run command must reject onrender.com regardless of case."""
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "--server", render_variant])
    assert result.exit_code != 0
    assert "decommissioned" in result.output.lower() or "onrender.com" in result.output.lower()


@pytest.mark.parametrize(
    "render_variant",
    [
        "https://VIENTO.ONRENDER.COM",
        "http://sub.onrender.com",
        "wss://mygateway.ONRENDER.COM/ws/runtime",
    ],
)
def test_render_url_case_variants_rejected_in_cli_config_set(tmp_path, monkeypatch, render_variant):
    """CLI config set server_url and http_url must reject all case variants of onrender.com."""
    runner = CliRunner()
    mgr = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", mgr)
    mgr.save_config(VientoConfig())

    # Test setting server_url
    res_server = runner.invoke(cli, ["config", "set", "server_url", render_variant])
    assert (
        "decommissioned" in res_server.output
        and "Render" in res_server.output
        and "gateway" in res_server.output
    )

    # Test setting http_url
    res_http = runner.invoke(cli, ["config", "set", "http_url", render_variant])
    assert (
        "decommissioned" in res_http.output
        and "Render" in res_http.output
        and "gateway" in res_http.output
    )

    # Verify not persisted
    loaded = mgr.load_config()
    assert loaded.server_url == ""
    assert loaded.http_url == ""


def test_validate_config_detects_case_variants_of_onrender():
    """validate_config must produce warnings for uppercase or mixed-case onrender.com URLs."""
    cfg = VientoConfig(
        server_url="wss://VIENTO.ONRENDER.COM/ws/runtime",
        http_url="https://SUB.ONRENDER.COM",
    )
    warnings = validate_config(cfg)
    assert any("server_url" in w and "onrender.com" in w for w in warnings)
    assert any("http_url" in w and "onrender.com" in w for w in warnings)


def test_doctor_detects_case_variant_of_onrender(tmp_path, monkeypatch):
    """viento doctor must report UNCONFIGURED when configured URL points to uppercase onrender.com."""
    runner = CliRunner()
    mgr = ConfigManager(base_dir=tmp_path)
    mgr.save_config(
        VientoConfig(
            server_url="wss://VIENTO.ONRENDER.COM/ws/runtime",
            http_url="https://VIENTO.ONRENDER.COM",
        )
    )
    monkeypatch.setattr(cli_main, "config_mgr", mgr)
    result = runner.invoke(cli, ["doctor"])
    assert result.exit_code == 0
    assert "UNCONFIGURED" in result.output


# =============================================================================
# 3. Headless and Port-Only URL Boundary Probes
# =============================================================================


@pytest.mark.parametrize(
    "headless_input",
    [
        ":8000",
        "http://:8000",
        "https://:443",
        "ws://:8000",
        "wss://:8000",
        "http:///",
        "http://",
        "https://",
        "ws://",
        "wss://",
        ":///",
        "http://:80/ws/runtime",
    ],
)
def test_headless_and_port_only_urls_rejected(headless_input):
    """Headless or port-only inputs must strictly raise ValueError in normalize_server_url."""
    with pytest.raises(ValueError):
        normalize_server_url(headless_input)


@pytest.mark.parametrize(
    "invalid_port_input",
    [
        "http://localhost:0",
        "http://localhost:65536",
        "http://localhost:99999",
        "http://localhost:-1",
        "localhost:0",
        "localhost:65536",
        "localhost:70000",
        "[::1]:0",
        "[::1]:65536",
        "[::1]:99999",
        "http://[::1]:0",
        "http://[::1]:65536",
    ],
)
def test_invalid_ports_rejected(invalid_port_input):
    """Port numbers outside [1, 65535] must raise ValueError."""
    with pytest.raises(ValueError):
        normalize_server_url(invalid_port_input)


# =============================================================================
# 4. Schemeless IPv6, Bare IPv6, Userinfo, and Rogue Schemes
# =============================================================================


def test_schemeless_ipv6_loopback_and_ports():
    """Verify schemeless IPv6 loopbacks route to local schemes (ws://, http://)."""
    # Bracketed with port
    ws, http = normalize_server_url("[::1]:8000")
    assert ws == "ws://[::1]:8000/ws/runtime"
    assert http == "http://[::1]:8000"

    # Bracketed without port
    ws, http = normalize_server_url("[::1]")
    assert ws == "ws://[::1]/ws/runtime"
    assert http == "http://[::1]"

    # Bare IPv6 loopback
    ws, http = normalize_server_url("::1")
    assert ws == "ws://[::1]/ws/runtime"
    assert http == "http://[::1]"


def test_schemeless_remote_ipv6():
    """Verify schemeless remote IPv6 routes to secure schemes (wss://, https://)."""
    # Bracketed remote IPv6
    ws, http = normalize_server_url("[2001:db8::1]:8443")
    assert ws == "wss://[2001:db8::1]:8443/ws/runtime"
    assert http == "https://[2001:db8::1]:8443"

    # Bare remote IPv6
    ws, http = normalize_server_url("2001:db8::1")
    assert ws == "wss://[2001:db8::1]/ws/runtime"
    assert http == "https://[2001:db8::1]"


def test_userinfo_in_schemeless_and_explicit_urls():
    """Verify userinfo preservation in server URLs."""
    # Explicit scheme with userinfo
    ws, http = normalize_server_url("http://admin:secret@localhost:8000")
    assert ws == "ws://admin:secret@localhost:8000/ws/runtime"
    assert http == "http://admin:secret@localhost:8000"

    # Schemeless with userinfo
    ws, http = normalize_server_url("admin:secret@localhost:8000")
    assert ws == "ws://admin:secret@localhost:8000/ws/runtime"
    assert http == "http://admin:secret@localhost:8000"

    # Schemeless IPv6 with userinfo
    ws, http = normalize_server_url("user:pass@[::1]:8000")
    assert ws == "ws://user:pass@[::1]:8000/ws/runtime"
    assert http == "http://user:pass@[::1]:8000"


@pytest.mark.parametrize(
    "rogue_uri",
    [
        "javascript:alert(1)",
        "data:text/html;base64,PHNjcmlwdD4=",
        "mailto:user@example.com",
        "urn:isbn:0451450523",
        "about:blank",
        "tel:+1234567890",
        "file:///etc/passwd",
        "gopher://localhost:70",
        "::::",
        "@localhost:8000",
        "mailto:admin@localhost",
    ],
)
def test_rogue_and_non_hierarchical_uris_rejected(rogue_uri):
    """Rogue non-hierarchical URI schemes and malformed strings must raise ValueError."""
    with pytest.raises(ValueError):
        normalize_server_url(rogue_uri)


# =============================================================================
# 5. Double /v1 and Trailing Slashes in SDK Clients
# =============================================================================


@pytest.mark.parametrize(
    "input_url,expected_base",
    [
        ("http://localhost:8000", "http://localhost:8000"),
        ("http://localhost:8000/", "http://localhost:8000"),
        ("http://localhost:8000/v1", "http://localhost:8000"),
        ("http://localhost:8000/v1/", "http://localhost:8000"),
        ("https://api.gateway.com/custom/v1", "https://api.gateway.com/custom"),
        ("https://api.gateway.com/custom/v1/", "https://api.gateway.com/custom"),
        ("ws://localhost:8000/ws/runtime", "http://localhost:8000"),
        ("ws://localhost:8000/ws/runtime/", "http://localhost:8000"),
        ("wss://remote.gateway.ai/ws/runtime", "https://remote.gateway.ai"),
        ("wss://remote.gateway.ai/ws/runtime/", "https://remote.gateway.ai"),
    ],
)
def test_sdk_client_base_url_normalization(input_url, expected_base):
    """SDK clients must cleanly normalize /v1, /ws/runtime, and trailing slashes."""
    client_sync = VientoClient(base_url=input_url)
    assert client_sync.base_url == expected_base

    client_async = AsyncVientoClient(base_url=input_url)
    assert client_async.base_url == expected_base


# =============================================================================
# 6. CLI config set Boolean and Numeric Type Safety
# =============================================================================


@pytest.mark.parametrize(
    "val_str,expected_bool",
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        ("YES", True),
        ("on", True),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("no", False),
        ("NO", False),
        ("off", False),
    ],
)
def test_cli_config_set_boolean_valid(tmp_path, monkeypatch, val_str, expected_bool):
    """CLI config set log_json must accept all truthy and falsy representations."""
    runner = CliRunner()
    mgr = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", mgr)
    mgr.save_config(VientoConfig(log_json=not expected_bool))

    res = runner.invoke(cli, ["config", "set", "log_json", val_str])
    assert res.exit_code == 0
    assert "✔ Config updated: log_json =" in res.output

    loaded = mgr.load_config()
    assert loaded.log_json is expected_bool


def test_cli_config_set_boolean_invalid(tmp_path, monkeypatch):
    """CLI config set log_json must reject invalid non-boolean strings."""
    runner = CliRunner()
    mgr = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", mgr)
    mgr.save_config(VientoConfig(log_json=False))

    res = runner.invoke(cli, ["config", "set", "log_json", "not_a_bool"])
    assert "Invalid boolean value" in res.output

    loaded = mgr.load_config()
    assert loaded.log_json is False  # untouched


def test_cli_config_set_numeric_int_and_float(tmp_path, monkeypatch):
    """CLI config set must handle int and float validation properly."""
    runner = CliRunner()
    mgr = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", mgr)
    mgr.save_config(VientoConfig())

    # Valid int
    res = runner.invoke(cli, ["config", "set", "max_concurrency", "8"])
    assert res.exit_code == 0
    assert mgr.load_config().max_concurrency == 8

    # Invalid int
    res = runner.invoke(cli, ["config", "set", "max_concurrency", "eight"])
    assert "Invalid integer value" in res.output
    assert mgr.load_config().max_concurrency == 8  # unchanged

    # Valid float
    res = runner.invoke(cli, ["config", "set", "reconnect_base_delay", "3.5"])
    assert res.exit_code == 0
    assert mgr.load_config().reconnect_base_delay == 3.5

    # Invalid float
    res = runner.invoke(cli, ["config", "set", "reconnect_base_delay", "three_point_five"])
    assert "Invalid float value" in res.output
    assert mgr.load_config().reconnect_base_delay == 3.5  # unchanged


def test_cli_config_set_server_url_syncs_http_url(tmp_path, monkeypatch):
    """Setting server_url via CLI automatically updates http_url if not set."""
    runner = CliRunner()
    mgr = ConfigManager(base_dir=tmp_path)
    monkeypatch.setattr(cli_main, "config_mgr", mgr)
    mgr.save_config(VientoConfig())

    res = runner.invoke(cli, ["config", "set", "server_url", "http://localhost:9000"])
    assert res.exit_code == 0

    loaded = mgr.load_config()
    assert loaded.server_url == "ws://localhost:9000/ws/runtime"
    assert loaded.http_url == "http://localhost:9000"

    # Clearing server_url clears http_url too
    res = runner.invoke(cli, ["config", "set", "server_url", ""])
    assert res.exit_code == 0
    loaded = mgr.load_config()
    assert loaded.server_url == ""
    assert loaded.http_url == ""
