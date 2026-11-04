"""
Tier 1: Feature Coverage — CLI Gateway Command (viento serve / viento gateway).

Covers:
- Feature 25: CLI Gateway Command (viento serve and alias viento gateway)
- Feature 26: Packaging & Dependency Declaration (graceful import diagnostics)
"""

from unittest.mock import patch

import pytest
from click.testing import CliRunner

from tests.e2e.conftest import HAS_SERVER
from viento.cli.main import cli


class TestTier1CLIServe:
    """Tests for CLI serve/gateway command registration, options, and error handling."""

    def test_cli_help_lists_serve_or_gateway(self):
        """
        Feature 25: Verify viento --help lists serve and/or gateway commands.
        """
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        output = result.output.lower()

        # Check if serve or gateway command is registered
        if HAS_SERVER:
            assert "serve" in output or "gateway" in output

    def test_cli_serve_help(self):
        """
        Feature 25: Verify viento serve --help returns 0 and displays server flags.
        """
        if not HAS_SERVER:
            pytest.skip("viento serve command implemented in core engine")

        runner = CliRunner()
        result = runner.invoke(cli, ["serve", "--help"])
        assert result.exit_code == 0
        output = result.output.lower()
        assert "--host" in output or "-h" in output
        assert "--port" in output or "-p" in output

    def test_cli_gateway_alias_help(self):
        """
        Feature 25: Verify viento gateway --help functions as alias for serve.
        """
        if not HAS_SERVER:
            pytest.skip("viento gateway alias implemented in core engine")

        runner = CliRunner()
        result = runner.invoke(cli, ["gateway", "--help"])
        assert result.exit_code == 0
        output = result.output.lower()
        assert "--host" in output or "-h" in output
        assert "--port" in output or "-p" in output

    def test_cli_serve_missing_dependencies_diagnostic(self):
        """
        Feature 26: Verify that if server dependencies (e.g. uvicorn) fail to import,
        viento serve catches the error and displays a clear diagnostic message.
        """
        if not HAS_SERVER:
            pytest.skip("viento serve command implemented in core engine")

        runner = CliRunner()
        # Simulate missing uvicorn by patching import
        with patch.dict("sys.modules", {"uvicorn": None}):
            result = runner.invoke(cli, ["serve"])
            # Should exit cleanly or with code 1, not with unhandled raw Python traceback
            assert result.exit_code != 0
            # Should display guidance regarding dependencies
            output = result.output.lower()
            assert "uvicorn" in output or "dependency" in output or "install" in output
