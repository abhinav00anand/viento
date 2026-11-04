"""
Rich Terminal Banners for Cloudflare Quick Tunnel and Standalone Sharing.

Displays prominent, beautifully formatted panels with public endpoints,
API keys, and quick test cURL snippets.
"""

from __future__ import annotations

from typing import Any, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from viento.tunnel.cloudflare import TunnelInfo


def print_serve_tunnel_banner(
    tunnel_info: TunnelInfo,
    config: Any,
    console: Optional[Console] = None,
) -> None:
    """
    Display public gateway details for 'viento serve --tunnel'.

    Args:
        tunnel_info: Information about the active Cloudflare tunnel.
        config: Active ServerConfig object.
        console: Optional Rich Console instance.
    """
    c = console or Console()
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", justify="right")
    table.add_column(style="bold white")

    table.add_row("Public Gateway URL:", f"[bold green]{tunnel_info.url}[/bold green]")
    table.add_row("OpenAI Base URL:", f"[bold green]{tunnel_info.openai_url}[/bold green]")
    table.add_row("WebSocket Mesh URL:", f"[bold cyan]{tunnel_info.ws_url}[/bold cyan]")
    table.add_row("Local Target:", f"[dim]{tunnel_info.local_url}[/dim]")

    master_key = getattr(config, "master_api_key", None)
    if master_key:
        raw_key = (
            master_key.get_secret_value()
            if hasattr(master_key, "get_secret_value")
            else str(master_key)
        )
        table.add_row("Master API Key:", f"[bold yellow]{raw_key}[/bold yellow]")
    else:
        table.add_row("Master API Key:", "[dim]None (Open Gateway)[/dim]")

    bootstrap_key = getattr(config, "bootstrap_key", None)
    if bootstrap_key:
        raw_boot = (
            bootstrap_key.get_secret_value()
            if hasattr(bootstrap_key, "get_secret_value")
            else str(bootstrap_key)
        )
        table.add_row("Bootstrap Key:", f"[bold yellow]{raw_boot}[/bold yellow]")
    else:
        table.add_row("Bootstrap Key:", "[dim]None (Open Bootstrap)[/dim]")

    quick_curl = f"curl {tunnel_info.openai_url}/models"
    if master_key:
        raw_key = (
            master_key.get_secret_value()
            if hasattr(master_key, "get_secret_value")
            else str(master_key)
        )
        quick_curl += f' \\\n    -H "Authorization: Bearer {raw_key}"'

    warning_text = (
        "\n[bold yellow]⚠ EPHEMERAL QUICK TUNNEL NOTICE:[/bold yellow]\n"
        "[dim]This tunnel is public and temporary (*.trycloudflare.com).\n"
        "It will terminate immediately when this process stops.\n"
        "Never share sensitive data over untrusted networks.[/dim]\n\n"
        f"[bold white]Quick Test Command:[/bold white]\n  [cyan]{quick_curl}[/cyan]"
    )

    panel = Panel(
        table,
        title="[bold green]🌐 VIENTO CLOUDFLARE QUICK TUNNEL ACTIVE[/bold green]",
        subtitle=warning_text,
        border_style="bright_cyan",
        padding=(1, 2),
    )
    c.print(panel)


def print_standalone_banner(
    tunnel_info: TunnelInfo,
    api_key: str,
    models: List[str],
    backend_name: str,
    console: Optional[Console] = None,
) -> None:
    """
    Display instant GPU sharing details for 'viento run --standalone'.

    Args:
        tunnel_info: Information about the active Cloudflare tunnel.
        api_key: Active Master API key.
        models: List of available model names.
        backend_name: Name of inference backend (e.g. ollama, vllm).
        console: Optional Rich Console instance.
    """
    c = console or Console()
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", justify="right")
    table.add_column(style="bold white")

    table.add_row("Public OpenAI Endpoint:", f"[bold green]{tunnel_info.openai_url}[/bold green]")
    table.add_row("API Key:", f"[bold yellow]{api_key}[/bold yellow]")
    table.add_row("Active Backend:", f"[bold magenta]{backend_name}[/bold magenta]")
    models_str = ", ".join(models) if models else "Auto-discovering..."
    table.add_row("Registered Models:", f"[bold white]{models_str}[/bold white]")
    table.add_row("Status:", "[bold green]Online & Ready for Inference Jobs[/bold green]")

    first_model = models[0] if models else "default"
    curl_sample = (
        f"curl {tunnel_info.openai_url}/chat/completions \\\n"
        f'  -H "Authorization: Bearer {api_key}" \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f"  -d '{{\"model\": \"{first_model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}]}}'"
    )

    help_text = (
        "\n[bold yellow]⚡ INSTANT GPU SHARING ACTIVE[/bold yellow]\n"
        "[dim]Your local GPU is now accessible globally via Cloudflare Quick Tunnel!\n"
        "Share the OpenAI Base URL and API Key with your application or teammates.\n"
        "Press Ctrl+C at any time to shut down the tunnel and gateway.[/dim]\n\n"
        "[bold white]Try an Inference Query:[/bold white]\n"
        f"[cyan]{curl_sample}[/cyan]"
    )

    panel = Panel(
        table,
        title="[bold green]🚀 VIENTO STANDALONE GPU SHARING[/bold green]",
        subtitle=help_text,
        border_style="bright_magenta",
        padding=(1, 2),
    )
    c.print(panel)
