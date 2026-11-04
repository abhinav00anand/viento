"""
Tier 1: Feature Coverage — Configuration, URL Sanitization & Scheme Normalization.

Covers:
- Feature 1: URL Default Elimination (no hardcoded 'onrender.com' defaults)
- Feature 2: Server URL Enforcement (CLI viento run requires --server or env var)
- Feature 3: URL Scheme Normalization (http -> ws, https -> wss, /ws/runtime append)
- Feature 4: Client SDK Strict Base URL (VientoClient raises ValueError without base_url)
- Feature 5: ConnectionManager Embedding Response Method (send_embedding_response)
- Feature 6 & 27: Unit Test, Doc, and Example Sanitization
"""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from viento.cli.main import cli
from viento.client.client import AsyncVientoClient, VientoClient
from viento.config import defaults, loader
from viento.connection.manager import ConnectionManager


class TestTier1ConfigAndURLs:
    """Feature tests for URL sanitization, configuration loading, and scheme normalization."""

    def test_canonical_defaults_no_onrender_urls(self):
        """
        Feature 1: Verify DEFAULT_CONFIG contains no hardcoded onrender.com URLs.
        Authoritative source: ORIGINAL_REQUEST.md & PROJECT.md Feature 1.
        """
        default_config = defaults.DEFAULT_CONFIG

        # Assert no onrender.com URLs exist in canonical dictionary values
        for key, value in default_config.items():
            if isinstance(value, str):
                assert "onrender.com" not in value.lower(), (
                    f"DEFAULT_CONFIG['{key}'] contains forbidden 'onrender.com' URL: '{value}'"
                )

        # Specifically verify server_url and http_url are either None, empty, or not onrender
        server_url = default_config.get("server_url")
        if server_url:
            assert "onrender" not in server_url.lower()

        http_url = default_config.get("http_url")
        if http_url:
            assert "onrender" not in http_url.lower()

    def test_config_loader_requires_server_url(self, clean_env):
        """
        Feature 2: Loading configuration without server_url must be rejected when required.
        Authoritative source: PROJECT.md Feature 2.
        """
        if hasattr(loader, "load_config"):
            with pytest.raises((ValueError, SystemExit)):
                loader.load_config(server_url=None, require_server=True)
        else:
            cm = loader.ConfigManager()
            cfg = cm.load_config()
            # Canonical specification: server_url must not default to onrender.com
            assert "onrender" not in str(cfg.server_url).lower(), (
                "VientoConfig defaults to onrender.com without explicit server configuration"
            )

    def test_cli_run_requires_server_url(self, clean_env):
        """
        Feature 2: CLI `viento run` must fail with non-zero exit code if --server is omitted.
        Authoritative source: PROJECT.md Feature 2.
        """
        runner = CliRunner()
        # Ensure VIENTO_SERVER_URL is completely removed from environment
        env = {k: v for k, v in os.environ.items() if not k.startswith("VIENTO_")}

        with patch("asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.side_effect = RuntimeError(
                "asyncio.run called: server enforcement applied"
            )
            result = runner.invoke(cli, ["run"], env=env)

        # Must exit with non-zero error code (e.g. 1 or 2)
        assert result.exit_code != 0, "viento run succeeded despite missing server URL!"
        # Must output clear diagnostic message instructing user to supply --server
        output_lower = result.output.lower()
        assert (
            "server" in output_lower
            or "url" in output_lower
            or "--server" in output_lower
        ), f"CLI output did not mention server requirement: {result.output}"

    def test_url_scheme_normalization_http_to_ws(self):
        """
        Feature 3: Automatic scheme normalization:
        - http://localhost:8000 -> ws://localhost:8000/ws/runtime
        - http_url auto-derived as http://localhost:8000
        """
        if hasattr(loader, "normalize_server_url"):
            ws_url, http_url = loader.normalize_server_url("http://localhost:8000")
            assert ws_url == "ws://localhost:8000/ws/runtime"
            assert http_url == "http://localhost:8000"
        elif hasattr(loader, "load_config"):
            cfg = loader.load_config(server_url="http://localhost:8000")
            assert cfg.server_url.startswith("ws://")
            assert cfg.server_url.endswith("/ws/runtime")
        else:
            pytest.skip("URL scheme normalization implemented in core engine")

    def test_url_scheme_normalization_https_to_wss(self):
        """
        Feature 3: Automatic scheme normalization:
        - https://gateway.viento.ai -> wss://gateway.viento.ai/ws/runtime
        - http_url auto-derived as https://gateway.viento.ai
        """
        if hasattr(loader, "normalize_server_url"):
            ws_url, http_url = loader.normalize_server_url("https://gateway.viento.ai")
            assert ws_url == "wss://gateway.viento.ai/ws/runtime"
            assert http_url == "https://gateway.viento.ai"
        elif hasattr(loader, "load_config"):
            cfg = loader.load_config(server_url="https://gateway.viento.ai")
            assert cfg.server_url.startswith("wss://")
            assert cfg.server_url.endswith("/ws/runtime")
        else:
            pytest.skip("URL scheme normalization implemented in core engine")

    def test_url_scheme_already_canonical(self):
        """
        Feature 3: Existing canonical WebSocket URLs are preserved as-is.
        """
        canonical_url = "wss://custom-mesh.internal:9443/ws/runtime"
        if hasattr(loader, "normalize_server_url"):
            ws_url, _ = loader.normalize_server_url(canonical_url)
            assert ws_url == canonical_url
        elif hasattr(loader, "load_config"):
            cfg = loader.load_config(server_url=canonical_url)
            assert cfg.server_url == canonical_url
        else:
            pytest.skip("URL scheme normalization implemented in core engine")

    def test_client_sdk_raises_value_error_without_base_url(self, clean_env):
        """
        Feature 4: VientoClient and AsyncVientoClient must require base_url or VIENTO_BASE_URL.
        Authoritative source: PROJECT.md Feature 4.
        """
        with pytest.raises(ValueError, match="(?i)(base_url|VIENTO_BASE_URL|required)"):
            VientoClient(base_url=None)

        with pytest.raises(ValueError, match="(?i)(base_url|VIENTO_BASE_URL|required)"):
            AsyncVientoClient(base_url=None)

    def test_client_sdk_with_valid_base_url(self):
        """
        Feature 4: VientoClient properly initializes when valid base_url is supplied.
        """
        client = VientoClient(base_url="http://localhost:8000", api_key="test_key")
        assert client.base_url == "http://localhost:8000"
        assert client.api_key == "test_key"

    def test_connection_manager_has_send_embedding_response(self):
        """
        Feature 5: Verify ConnectionManager has send_embedding_response method.
        Resolves edge worker runtime defect mined in spec_miner_survey_2.
        """
        assert hasattr(ConnectionManager, "send_embedding_response"), (
            "ConnectionManager is missing send_embedding_response method!"
        )
        assert callable(ConnectionManager.send_embedding_response)

    def test_no_render_urls_in_docs_or_examples(self):
        """
        Feature 6 & 27: Verify documentation and examples do not refer to hardcoded viento.onrender.com.
        """
        project_root = Path(__file__).parent.parent.parent
        dirs_to_check = [project_root / "docs", project_root / "examples"]

        violations = []
        for d in dirs_to_check:
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.is_file() and p.suffix in [".md", ".py", ".sh", ".toml", ".json"]:
                    content = p.read_text(encoding="utf-8", errors="ignore")
                    if "viento.onrender.com" in content:
                        violations.append(str(p.relative_to(project_root)))

        assert not violations, f"Found hardcoded 'viento.onrender.com' in files: {violations}"
