"""
Unit Tests for Cloudflare Quick Tunnel and Instant GPU Sharing.

Covers:
- Regex TryCloudflare URL and subdomain parsing (text, JSON, ANSI)
- Platform download URL and filename mapping
- Binary discovery in PATH and ~/.viento/bin/
- Subprocess lifecycle management (start, URL wait, drainage task, stop)
- Error conditions (timeouts, early subprocess termination, missing binary)
- Rich terminal banners rendering
- Click CLI options integration (--tunnel, --standalone)
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner
from rich.console import Console

from viento.cli.main import cli
from viento.server.config import ServerConfig
from viento.tunnel.banner import print_serve_tunnel_banner, print_standalone_banner
from viento.tunnel.cloudflare import (
    TRYCLOUDFLARE_REGEX,
    CloudflareTunnel,
    TunnelInfo,
    _cleanup_all_active_tunnels,
    ensure_cloudflared,
    find_cloudflared_binary,
    get_cloudflared_download_info,
)


class TestCloudflareRegexAndParsing:
    """Test regex extraction across various cloudflared output formats."""

    def test_regex_plain_text(self):
        line = "2026-11-03T12:00:00Z INF |  https://brave-frog-741.trycloudflare.com  |"
        match = TRYCLOUDFLARE_REGEX.search(line)
        assert match is not None
        assert match.group(0) == "https://brave-frog-741.trycloudflare.com"
        assert match.group(1) == "brave-frog-741"

    def test_regex_json_format(self):
        line = '{"level":"info","message":"https://swift-wolf-123.trycloudflare.com","time":"2026-11-03"}'
        match = TRYCLOUDFLARE_REGEX.search(line)
        assert match is not None
        assert match.group(0) == "https://swift-wolf-123.trycloudflare.com"
        assert match.group(1) == "swift-wolf-123"

    def test_regex_ansi_escape_codes(self):
        line = "\x1b[32mhttps://calm-hawk-555.trycloudflare.com\x1b[0m\n"
        match = TRYCLOUDFLARE_REGEX.search(line)
        assert match is not None
        assert match.group(0) == "https://calm-hawk-555.trycloudflare.com"
        assert match.group(1) == "calm-hawk-555"

    def test_regex_no_match(self):
        line = "2026-11-03T12:00:00Z INF Starting tunnel id=12345678"
        assert TRYCLOUDFLARE_REGEX.search(line) is None


class TestPlatformBinaryDiscovery:
    """Test OS detection and binary search logic."""

    def test_download_info_windows(self):
        with (
            patch("platform.system", return_value="Windows"),
            patch("platform.machine", return_value="AMD64"),
        ):
            url, filename, is_archive = get_cloudflared_download_info()
            assert "windows-amd64.exe" in url
            assert filename == "cloudflared.exe"
            assert is_archive is False

    def test_download_info_darwin_arm64(self):
        with (
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
        ):
            url, filename, is_archive = get_cloudflared_download_info()
            assert "darwin-arm64.tgz" in url
            assert filename == "cloudflared"
            assert is_archive is True

    def test_download_info_linux_x86_64(self):
        with (
            patch("platform.system", return_value="Linux"),
            patch("platform.machine", return_value="x86_64"),
        ):
            url, filename, is_archive = get_cloudflared_download_info()
            assert "linux-amd64" in url
            assert filename == "cloudflared"
            assert is_archive is False

    def test_find_binary_in_path(self, tmp_path):
        fake_binary = tmp_path / "cloudflared"
        fake_binary.write_text("#!/bin/sh")
        with patch("shutil.which", return_value=str(fake_binary)):
            found = find_cloudflared_binary()
            assert found == Path(fake_binary)

    def test_find_binary_not_found(self):
        with (
            patch("shutil.which", return_value=None),
            patch("pathlib.Path.is_file", return_value=False),
        ):
            found = find_cloudflared_binary()
            assert found is None

    def test_ensure_cloudflared_already_installed(self, tmp_path):
        fake_binary = tmp_path / "cloudflared"
        with patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=fake_binary):
            result = ensure_cloudflared()
            assert result == fake_binary

    def test_ensure_cloudflared_missing_non_interactive_raises(self):
        with (
            patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None),
            patch("sys.stdin.isatty", return_value=False),
        ):
            with pytest.raises(FileNotFoundError, match="cloudflared binary is required"):
                ensure_cloudflared(auto_install=False)

    def test_ensure_cloudflared_auto_install_triggers_download(self, tmp_path):
        fake_downloaded = tmp_path / "cloudflared"
        with (
            patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None),
            patch("viento.tunnel.cloudflare.download_cloudflared", return_value=fake_downloaded),
        ):
            result = ensure_cloudflared(auto_install=True)
            assert result == fake_downloaded


class TestCloudflareTunnelLifecycle:
    """Test async lifecycle of the CloudflareTunnel supervisor."""

    @pytest.mark.asyncio
    async def test_tunnel_start_and_stop_success(self, tmp_path):
        fake_binary = tmp_path / "cloudflared"
        fake_binary.write_text("dummy")

        # Mock stdout stream yielding logs and the trycloudflare URL
        mock_stdout = AsyncMock()
        mock_stdout.readline.side_effect = [
            b"2026-11-03 INF Starting tunnel\n",
            b"2026-11-03 INF Registered at edge\n",
            b"2026-11-03 INF https://test-runner-42.trycloudflare.com\n",
            b"2026-11-03 INF connection open\n",
            b"",
        ]
        mock_stdout.at_eof.return_value = False

        mock_proc = MagicMock()
        mock_proc.pid = 99999
        mock_proc.returncode = None
        mock_proc.stdout = mock_stdout
        mock_proc.wait = AsyncMock(return_value=0)
        mock_proc.terminate = MagicMock()
        mock_proc.kill = MagicMock()

        tunnel = CloudflareTunnel(
            local_port=8000,
            local_host="127.0.0.1",
            binary_path=fake_binary,
            timeout=5.0,
        )

        with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
            info = await tunnel.start()

            assert isinstance(info, TunnelInfo)
            assert info.url == "https://test-runner-42.trycloudflare.com"
            assert info.subdomain == "test-runner-42"
            assert info.ws_url == "wss://test-runner-42.trycloudflare.com/ws/runtime"
            assert info.openai_url == "https://test-runner-42.trycloudflare.com/v1"
            assert info.local_url == "http://127.0.0.1:8000"
            assert info.process_pid == 99999

            # Stop tunnel
            with patch("psutil.Process") as mock_psutil_cls:
                mock_psutil_proc = MagicMock()
                mock_psutil_proc.children.return_value = []
                mock_psutil_cls.return_value = mock_psutil_proc
                with patch("psutil.wait_procs", return_value=([], [])):
                    await tunnel.stop()

            assert tunnel.process is None
            assert tunnel._drain_task is None

    @pytest.mark.asyncio
    async def test_tunnel_timeout_raises_runtime_error(self, tmp_path):
        fake_binary = tmp_path / "cloudflared"
        fake_binary.write_text("dummy")

        mock_stdout = AsyncMock()
        mock_stdout.readline.side_effect = [
            b"2026-11-03 INF Connecting to edge...\n",
            b"",
        ]
        mock_stdout.at_eof.return_value = True

        mock_proc = MagicMock()
        mock_proc.pid = 99998
        mock_proc.returncode = None
        mock_proc.stdout = mock_stdout
        mock_proc.wait = AsyncMock(return_value=0)

        tunnel = CloudflareTunnel(
            local_port=8000,
            binary_path=fake_binary,
            timeout=0.2,
        )

        with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
            with patch("psutil.Process"):
                with pytest.raises(
                    RuntimeError, match="Failed to obtain Cloudflare Quick Tunnel URL"
                ):
                    await tunnel.start()

    @pytest.mark.asyncio
    async def test_tunnel_async_context_manager(self, tmp_path):
        fake_binary = tmp_path / "cloudflared"
        fake_binary.write_text("dummy")

        mock_stdout = AsyncMock()
        mock_stdout.readline.side_effect = [
            b"https://ctx-mgr-123.trycloudflare.com\n",
            b"",
        ]
        mock_stdout.at_eof.return_value = False

        mock_proc = MagicMock()
        mock_proc.pid = 99997
        mock_proc.returncode = None
        mock_proc.stdout = mock_stdout
        mock_proc.wait = AsyncMock(return_value=0)

        with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
            with patch("psutil.Process"):
                async with CloudflareTunnel(local_port=8080, binary_path=fake_binary) as t_info:
                    assert t_info.subdomain == "ctx-mgr-123"

    def test_atexit_cleanup_hook(self):
        mock_tunnel = MagicMock()
        from viento.tunnel.cloudflare import _active_tunnels

        _active_tunnels.add(mock_tunnel)
        try:
            _cleanup_all_active_tunnels()
            mock_tunnel.stop_sync.assert_called_once()
        finally:
            _active_tunnels.discard(mock_tunnel)


class TestTunnelBanners:
    """Test banner formatting and rendering with Rich Console."""

    def test_serve_tunnel_banner(self):
        info = TunnelInfo(
            url="https://gold-lion-12.trycloudflare.com",
            ws_url="wss://gold-lion-12.trycloudflare.com/ws/runtime",
            openai_url="https://gold-lion-12.trycloudflare.com/v1",
            local_url="http://127.0.0.1:8000",
            process_pid=1234,
            subdomain="gold-lion-12",
        )
        cfg = ServerConfig(
            master_api_key="vnt_live_testkey123",
            bootstrap_key="vnt_boot_secret456",
        )
        test_console = Console(record=True, width=100)
        print_serve_tunnel_banner(info, cfg, console=test_console)
        output = test_console.export_text()
        assert "gold-lion-12.trycloudflare.com" in output
        assert "vnt_live_testkey123" in output
        assert "vnt_boot_secret456" in output
        assert "EPHEMERAL QUICK TUNNEL NOTICE" in output

    def test_standalone_banner(self):
        info = TunnelInfo(
            url="https://swift-otter-99.trycloudflare.com",
            ws_url="wss://swift-otter-99.trycloudflare.com/ws/runtime",
            openai_url="https://swift-otter-99.trycloudflare.com/v1",
            local_url="http://127.0.0.1:8000",
            process_pid=5678,
            subdomain="swift-otter-99",
        )
        test_console = Console(record=True, width=100)
        print_standalone_banner(
            tunnel_info=info,
            api_key="vnt_live_standalonemasterkey",
            models=["llama3:8b", "mistral:7b"],
            backend_name="ollama",
            console=test_console,
        )
        output = test_console.export_text()
        assert "swift-otter-99.trycloudflare.com" in output
        assert "vnt_live_standalonemasterkey" in output
        assert "llama3:8b, mistral:7b" in output
        assert "INSTANT GPU SHARING ACTIVE" in output


class TestCLITunnelIntegration:
    """Test CLI commands handling tunnel flags."""

    def test_cli_serve_tunnel_flag_in_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["serve", "--help"])
        assert result.exit_code == 0
        assert "--tunnel" in result.output
        assert "--auto-install-tunnel" in result.output

    def test_cli_run_standalone_flags_in_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "--help"])
        assert result.exit_code == 0
        assert "--standalone" in result.output
        assert "--tunnel" in result.output
        assert "--gateway-port" in result.output
        assert "--auto-install-tunnel" in result.output
