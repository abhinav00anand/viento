"""
Tunnel supervisor and CLI integration test suite.

Author: (Cloudflare Tunnel & CLI Stress Verifier)
Covers:
1. Adversarial TryCloudflare regex extraction (ANSI codes, false positives, noise, multi-line)
2. Binary discovery in headless vs interactive environments and env overrides
3. Pipe buffer drainage under high volume logs (>128KB) to prevent child process deadlocks
4. CLI isolation: verifying commands run without pre-importing viento.server and handle missing deps cleanly
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from viento.cli.main import cli
from viento.tunnel.cloudflare import (
    TRYCLOUDFLARE_REGEX,
    CloudflareTunnel,
    TunnelInfo,
    ensure_cloudflared,
    find_cloudflared_binary,
)


# =============================================================================
# 1. Adversarial TryCloudflare Regex Extraction
# =============================================================================
class TestAdversarialRegexExtraction:
    """Stress-test TRYCLOUDFLARE_REGEX against hostile, noisy, and deceptive outputs."""

    @pytest.mark.parametrize(
        "adversarial_line,expected_url,expected_subdomain",
        [
            # Case 1: Standard clean URL
            (
                "https://swift-wolf-123.trycloudflare.com",
                "https://swift-wolf-123.trycloudflare.com",
                "swift-wolf-123",
            ),
            # Case 2: ANSI terminal color sequences wrapping URL
            (
                "\x1b[1;32;40mhttps://colored-stream-999.trycloudflare.com\x1b[0m",
                "https://colored-stream-999.trycloudflare.com",
                "colored-stream-999",
            ),
            # Case 3: Embedded inside JSON log string
            (
                '{"time":"2026-11-03T12:00:00Z","level":"info","message":"Your quick tunnel: https://json-log-456.trycloudflare.com ready"}',
                "https://json-log-456.trycloudflare.com",
                "json-log-456",
            ),
            # Case 4: Surrounded by ASCII table border characters and extra spacing
            (
                "|  https://box-drawing-777.trycloudflare.com                                                |",
                "https://box-drawing-777.trycloudflare.com",
                "box-drawing-777",
            ),
            # Case 5: Hyphens, numbers, and uppercase characters in subdomain
            (
                "INF | https://A-B-C-1-2-3-xyz-99.trycloudflare.com |",
                "https://A-B-C-1-2-3-xyz-99.trycloudflare.com",
                "A-B-C-1-2-3-xyz-99",
            ),
            # Case 6: URL with path suffix (e.g. trailing slash or subpath)
            (
                "Tunnel open at https://path-suffix-123.trycloudflare.com/ws/runtime",
                "https://path-suffix-123.trycloudflare.com",
                "path-suffix-123",
            ),
            # Case 7: High density log prefix with brackets, timestamps, PID
            (
                "[2026-11-03 14:00:00.999] [INF] [PID:41234] [TUNNEL] https://heavy-prefix-333.trycloudflare.com [OK]",
                "https://heavy-prefix-333.trycloudflare.com",
                "heavy-prefix-333",
            ),
            # Case 8: Single character subdomain
            (
                "https://0.trycloudflare.com",
                "https://0.trycloudflare.com",
                "0",
            ),
        ],
    )
    def test_regex_positive_matches(self, adversarial_line, expected_url, expected_subdomain):
        match = TRYCLOUDFLARE_REGEX.search(adversarial_line)
        assert match is not None, f"Failed to match valid TryCloudflare line: {adversarial_line!r}"
        assert match.group(0) == expected_url
        assert match.group(1) == expected_subdomain

    @pytest.mark.parametrize(
        "deceptive_line",
        [
            # Deceptive 1: Not trycloudflare domain
            "https://evil-trycloudflare.com",
            # Deceptive 2: Different domain with trycloudflare in name
            "https://nottrycloudflare.com",
            # Deceptive 3: Official cloudflare docs, not quick tunnel
            "https://developers.cloudflare.com/cloudflare-one/connections/connect-apps",
            # Deceptive 4: HTTP instead of HTTPS (Cloudflare Quick Tunnels always emit HTTPS)
            "http://insecure-test-123.trycloudflare.com",
            # Deceptive 5: Plain text without URL scheme
            "swift-wolf-123.trycloudflare.com",
            # Deceptive 6: Empty or whitespace
            "",
            "   ",
            # Deceptive 7: Generic log without tunnel URL
            "2026-11-03T12:00:00Z INF Registered tunnel connection id=98765432-abcd",
        ],
    )
    def test_regex_negative_matches(self, deceptive_line):
        match = TRYCLOUDFLARE_REGEX.search(deceptive_line)
        assert match is None, f"Unexpected match on deceptive line: {deceptive_line!r}"


# =============================================================================
# 2. Binary Discovery in Headless vs Interactive Environments
# =============================================================================
class TestBinaryDiscoveryHeadlessVsInteractive:
    """Stress-test binary discovery, interactive prompts, and environment overrides."""

    def test_missing_binary_headless_raises_filenotfound(self):
        """In headless/non-interactive mode (no TTY), missing binary raises FileNotFoundError."""
        with patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None):
            with patch("sys.stdin.isatty", return_value=False):
                with patch.dict(os.environ, {}, clear=True):
                    with pytest.raises(FileNotFoundError, match="cloudflared binary is required"):
                        ensure_cloudflared(auto_install=False)

    def test_missing_binary_headless_with_auto_install_flag(self, tmp_path):
        """Passing auto_install=True in headless mode downloads without prompt."""
        fake_binary = tmp_path / "cloudflared"
        with patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None):
            with patch("sys.stdin.isatty", return_value=False):
                with patch(
                    "viento.tunnel.cloudflare.download_cloudflared", return_value=fake_binary
                ) as mock_dl:
                    result = ensure_cloudflared(auto_install=True)
                    assert result == fake_binary
                    mock_dl.assert_called_once()

    @pytest.mark.parametrize("env_val", ["1", "true"])
    def test_missing_binary_headless_with_env_override(self, tmp_path, env_val):
        """Setting VIENTO_AUTO_INSTALL_TUNNEL env var triggers auto-download in headless mode."""
        fake_binary = tmp_path / "cloudflared"
        with patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None):
            with patch("sys.stdin.isatty", return_value=False):
                with patch.dict(os.environ, {"VIENTO_AUTO_INSTALL_TUNNEL": env_val}):
                    with patch(
                        "viento.tunnel.cloudflare.download_cloudflared", return_value=fake_binary
                    ) as mock_dl:
                        result = ensure_cloudflared(auto_install=False)
                        assert result == fake_binary
                        mock_dl.assert_called_once()

    @pytest.mark.parametrize("confirm_input", ["y", "Y", "yes", "YES", ""])
    def test_missing_binary_interactive_user_confirms(self, tmp_path, confirm_input):
        """In interactive mode, user typing 'y', 'yes', or Enter triggers download."""
        fake_binary = tmp_path / "cloudflared"
        with patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None):
            with patch("sys.stdin.isatty", return_value=True):
                with patch("rich.console.Console.input", return_value=confirm_input):
                    with patch(
                        "viento.tunnel.cloudflare.download_cloudflared", return_value=fake_binary
                    ) as mock_dl:
                        result = ensure_cloudflared(auto_install=False)
                        assert result == fake_binary
                        mock_dl.assert_called_once()

    @pytest.mark.parametrize("decline_input", ["n", "N", "no", "cancel", "anything"])
    def test_missing_binary_interactive_user_declines(self, decline_input):
        """In interactive mode, user typing 'n' or anything other than yes raises FileNotFoundError."""
        with patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None):
            with patch("sys.stdin.isatty", return_value=True):
                with patch("rich.console.Console.input", return_value=decline_input):
                    with pytest.raises(FileNotFoundError, match="cloudflared binary is required"):
                        ensure_cloudflared(auto_install=False)

    def test_missing_binary_interactive_stdin_error(self):
        """If console.input raises EOFError (broken pipe / closed stdin), handle gracefully."""
        with patch("viento.tunnel.cloudflare.find_cloudflared_binary", return_value=None):
            with patch("sys.stdin.isatty", return_value=True):
                with patch("rich.console.Console.input", side_effect=EOFError("EOF on stdin")):
                    with pytest.raises(FileNotFoundError, match="cloudflared binary is required"):
                        ensure_cloudflared(auto_install=False)

    def test_find_binary_ignores_directory(self, tmp_path):
        """Ensure a directory named 'cloudflared' in PATH or local bin is not mistaken for a binary."""
        fake_dir = tmp_path / "cloudflared"
        fake_dir.mkdir()
        with patch("shutil.which", return_value=str(fake_dir)):
            with patch("pathlib.Path.is_file", return_value=False):
                assert find_cloudflared_binary() is None


# =============================================================================
# 3. Pipe Buffer Drainage Under High Volume Logs (>128KB)
# =============================================================================
class TestPipeBufferDrainageStress:
    """Verify background pipe drainage task consumes high volume logs without deadlock."""

    @pytest.mark.asyncio
    async def test_pipe_drainage_massive_log_volume_mocked(self, tmp_path):
        """Simulate child process generating >256KB of continuous log lines through pipe."""
        fake_binary = tmp_path / "cloudflared"
        fake_binary.write_text("mock")

        # Generate 4,000 lines of 64 bytes = 256KB of data
        lines = [
            b"2026-11-03 INF Tunnel active at https://stream-drain-test-123.trycloudflare.com\n"
        ]
        for i in range(4000):
            lines.append((f"2026-11-03 INF line {i:05d} " + "X" * 40 + "\n").encode("utf-8"))
        lines.append(b"")

        mock_stdout = AsyncMock()
        mock_stdout.readline.side_effect = lines
        mock_stdout.at_eof = MagicMock(return_value=False)

        mock_proc = MagicMock()
        mock_proc.pid = 88888
        mock_proc.returncode = None
        mock_proc.stdout = mock_stdout
        mock_proc.wait = AsyncMock(return_value=0)
        mock_proc.terminate = MagicMock()
        mock_proc.kill = MagicMock()

        tunnel = CloudflareTunnel(local_port=8000, binary_path=fake_binary, timeout=5.0)

        with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
            with patch("psutil.Process"):
                info = await tunnel.start()
                assert info.url == "https://stream-drain-test-123.trycloudflare.com"
                assert tunnel._drain_task is not None

                # Wait briefly to let _drain_stdout consume the backlog
                await asyncio.sleep(0.1)

                # Stop tunnel cleanly
                await tunnel.stop()
                assert tunnel._drain_task is None
                assert tunnel.process is None

    @pytest.mark.asyncio
    async def test_pipe_drainage_real_subprocess_256kb(self):
        """
        Empirically launch an actual OS child process that writes >128KB (256KB)
        of output to stdout to prove no OS-level pipe deadlock occurs.
        """
        # Python script that emits TryCloudflare URL, then immediately blasts 256KB of logs
        worker_code = """
import sys, time
sys.stdout.write("2026-11-03 INF Tunnel: https://real-subprocess-drain-555.trycloudflare.com\\n")
sys.stdout.flush()
# Blast 256KB of log lines into stdout
payload = ("2026-11-03 INF " + "A" * 60 + "\\n") * 3500
sys.stdout.write(payload)
sys.stdout.flush()
# Keep running until terminated by supervisor
time.sleep(30)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(worker_code)
            script_file = tf.name

        try:
            # Create a wrapper executable script
            if sys.platform == "win32":
                wrapper = Path(tempfile.gettempdir()) / f"cf_test_{os.getpid()}.bat"
                wrapper.write_text(f'@echo off\n"{sys.executable}" "{script_file}"\n')
            else:
                wrapper = Path(tempfile.gettempdir()) / f"cf_test_{os.getpid()}.sh"
                wrapper.write_text(f'#!/bin/sh\n"{sys.executable}" "{script_file}"\n')
                wrapper.chmod(0o755)

            tunnel = CloudflareTunnel(local_port=8000, binary_path=wrapper, timeout=10.0)

            # Start and parse URL
            info = await tunnel.start()
            assert isinstance(info, TunnelInfo)
            assert info.url == "https://real-subprocess-drain-555.trycloudflare.com"
            assert info.subdomain == "real-subprocess-drain-555"
            assert tunnel._drain_task is not None

            # Give background drainage task time to consume all 256KB
            await asyncio.sleep(0.5)

            # Ensure process is alive and drain task has not crashed
            assert tunnel.process is not None
            assert tunnel.process.returncode is None

            # Stop tunnel cleanly without deadlock
            await asyncio.wait_for(tunnel.stop(), timeout=5.0)
            assert tunnel.process is None
            assert tunnel._drain_task is None

        finally:
            Path(script_file).unlink(missing_ok=True)
            if "wrapper" in locals():
                Path(wrapper).unlink(missing_ok=True)


# =============================================================================
# 4. CLI Isolation & Execution Without Pre-Importing viento.server
# =============================================================================
class TestCLIIsolationAndMissingDeps:
    """Verify that CLI entrypoint and commands function without pre-importing viento.server."""

    def test_cli_import_does_not_pollute_server_modules(self):
        """A clean Python process importing viento.cli.main must not import uvicorn or fastapi."""
        cmd = [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import viento.cli.main\n"
                "assert 'uvicorn' not in sys.modules, 'uvicorn was eagerly imported'\n"
                "assert 'fastapi' not in sys.modules, 'fastapi was eagerly imported'\n"
                "print('PASS: No eager server imports')\n"
            ),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "PASS: No eager server imports" in proc.stdout

    def test_cli_commands_work_with_server_deps_blocked(self):
        """Core CLI commands must succeed even when server optional deps are completely blocked."""
        runner = CliRunner()
        with patch.dict("sys.modules", {"fastapi": None, "uvicorn": None}):
            # 1. Main --help
            res = runner.invoke(cli, ["--help"])
            assert res.exit_code == 0
            assert "serve" in res.output
            assert "gateway" in res.output
            assert "run" in res.output

            # 2. Version
            res_ver = runner.invoke(cli, ["version"])
            assert res_ver.exit_code == 0
            assert "SDK Package Version" in res_ver.output

            # 3. Doctor
            res_doc = runner.invoke(cli, ["doctor"])
            assert res_doc.exit_code == 0

            # 4. Run --help
            res_run_help = runner.invoke(cli, ["run", "--help"])
            assert res_run_help.exit_code == 0
            assert "--standalone" in res_run_help.output

            # 5. Serve --help
            res_srv_help = runner.invoke(cli, ["serve", "--help"])
            assert res_srv_help.exit_code == 0
            assert "--tunnel" in res_srv_help.output

    def test_cli_serve_missing_deps_shows_diagnostic_and_exits_1(self):
        """viento serve with missing uvicorn/fastapi exits with code 1 and rich diagnostic."""
        runner = CliRunner()
        with patch.dict("sys.modules", {"uvicorn": None}):
            res = runner.invoke(cli, ["serve"])
            assert res.exit_code == 1
            assert "Missing optional server dependency" in res.output
            # Bug: Currently fails if unescaped in Rich markup (renders as 'pip install "viento"')
            assert 'pip install "viento[server]"' in res.output

    def test_cli_run_standalone_missing_deps_shows_diagnostic_and_exits_1(self):
        """viento run --standalone with missing uvicorn/fastapi exits with code 1 and rich diagnostic."""
        runner = CliRunner()
        with patch.dict("sys.modules", {"fastapi": None}):
            res = runner.invoke(cli, ["run", "--standalone"])
            assert res.exit_code == 1
            assert "Standalone mode requires optional server dependencies" in res.output
            # Bug: Currently fails if unescaped in Rich markup (renders as 'pip install "viento"')
            assert 'pip install "viento[server]"' in res.output

    def test_cli_serve_when_fastapi_missing_is_registered_and_shows_diagnostic(self):
        """
        When fastapi is missing, 'viento serve' must still be registered on CLI
        and display the diagnostic panel, NOT fail with Click 'No such command serve'.
        """
        runner = CliRunner()
        with patch.dict("sys.modules", {"fastapi": None}):
            res = runner.invoke(cli, ["serve"])
            assert "No such command 'serve'" not in res.output
            assert res.exit_code == 1
            assert "fastapi" in res.output.lower()

    def test_cli_fresh_process_missing_fastapi_still_registers_serve(self):
        """
        In a fresh Python process where fastapi is not installed (e.g. worker-only node),
        importing viento.cli.main must still register 'serve' on cli so that
        the diagnostic panel is reachable rather than failing with 'No such command serve'.
        """
        code = (
            "import sys\n"
            "sys.modules['fastapi'] = None\n"
            "import viento.cli.main\n"
            "from click.testing import CliRunner\n"
            "runner = CliRunner()\n"
            "res = runner.invoke(viento.cli.main.cli, ['serve'])\n"
            "assert 'No such command' not in res.output, f'serve was not registered: {res.output}'\n"
            "assert res.exit_code == 1\n"
            "assert 'fastapi' in res.output.lower()\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert (
            proc.returncode == 0
        ), f"Process failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"

    def test_cli_serve_auto_generates_master_key_for_tunnel(self):
        """
        When --tunnel is passed without --api-key and without VIENTO_API_KEY,
        serve_command must auto-generate a secure vnt_live_<hex> key.
        """
        runner = CliRunner()
        with patch.dict(os.environ, {}, clear=True):
            with patch("viento.server.cli._check_server_dependencies"):
                with patch(
                    "viento.server.cli._run_gateway_with_tunnel", new_callable=AsyncMock
                ) as mock_run:
                    # We invoke serve with --tunnel
                    res = runner.invoke(cli, ["serve", "--tunnel", "--port", "8999"])
                    assert res.exit_code == 0
                    # The mock_run receives (cfg, tunnel_flag, auto_install_tunnel)
                    assert mock_run.called
                    cfg_arg = mock_run.call_args[0][0]
                    assert cfg_arg.master_api_key is not None
                    raw_key = cfg_arg.master_api_key.get_secret_value()
                    assert raw_key.startswith("vnt_live_")
                    assert len(raw_key) > 20
