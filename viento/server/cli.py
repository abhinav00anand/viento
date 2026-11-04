"""
CLI Commands for Viento Server Gateway (viento serve / viento gateway).

Provides Click CLI commands to boot the central FastAPI Gateway, manage reverse
WebSocket mesh tunnels, configure SSL/TLS encryption, and spawn ephemeral
Cloudflare Quick Tunnels for public self-hosting.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
from typing import Any, List, Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Defensive workaround for Python 3.14 Windows ujson DLL load edge case
try:
    import ujson  # noqa: F401
except (ImportError, Exception):
    sys.modules["ujson"] = None

console = Console()


def _render_startup_banner(cfg: Any, tunnel_url: Optional[str] = None) -> None:
    """Render a comprehensive, beautiful Rich startup banner in the terminal."""
    scheme = "https" if cfg.is_ssl_enabled else "http"
    ws_scheme = "wss" if cfg.is_ssl_enabled else "ws"

    base_url = f"{scheme}://{cfg.host}:{cfg.port}"
    ws_url = f"{ws_scheme}://{cfg.host}:{cfg.port}/ws/runtime"

    grid = Table.grid(padding=(0, 2))
    grid.add_column("Key", style="bold cyan")
    grid.add_column("Val", style="white")

    grid.add_row("REST Gateway", base_url)
    grid.add_row("OpenAI Base URL", f"{base_url}/v1")
    grid.add_row("Worker Tunnel URL", ws_url)
    grid.add_row("API Documentation", f"{base_url}/docs")
    grid.add_row("Health Probes", f"{base_url}/healthz")

    if tunnel_url:
        grid.add_row("Cloudflare Tunnel", f"[bold green]{tunnel_url}[/bold green]")
        grid.add_row("Public OpenAI URL", f"[bold green]{tunnel_url}/v1[/bold green]")
        grid.add_row(
            "Public Worker URL",
            f"[bold green]{tunnel_url.replace('https://', 'wss://')}/ws/runtime[/bold green]",
        )

    auth_worker = (
        "[bold green]Active (Shared Secret)[/bold green]"
        if cfg.bootstrap_key
        else "[yellow]Open (No Bootstrap Secret)[/yellow]"
    )
    grid.add_row("Worker Bootstrap Auth", auth_worker)

    auth_consumer = (
        "[bold green]Active (Master API Key)[/bold green]"
        if cfg.master_api_key
        else "[yellow]Open (No API Key Required)[/yellow]"
    )
    grid.add_row("Consumer REST Auth", auth_consumer)

    grid.add_row("Worker Heartbeat Timeout", f"{cfg.worker_timeout:.1f}s")
    grid.add_row("Inference Timeout", f"{cfg.job_timeout:.1f}s")

    ssl_status = (
        f"[bold green]Enabled (Key: {cfg.ssl_keyfile}, Cert: {cfg.ssl_certfile})[/bold green]"
        if cfg.is_ssl_enabled
        else "[dim]Disabled (Plaintext HTTP/WS)[/dim]"
    )
    grid.add_row("SSL / TLS Encryption", ssl_status)

    subtitle = "[dim]Press Ctrl+C to stop the gateway cleanly[/dim]"
    console.print(
        Panel(
            grid,
            title="[bold green]VIENTO SERVER GATEWAY[/bold green]",
            subtitle=subtitle,
            border_style="green",
        )
    )


def _check_server_dependencies() -> None:
    """Validate server optional dependencies and exit with Rich diagnostic panel if missing."""
    missing: List[str] = []
    try:
        import uvicorn

        if uvicorn is None:
            missing.append("uvicorn")
    except (ImportError, Exception):
        missing.append("uvicorn")

    try:
        import fastapi

        if fastapi is None:
            missing.append("fastapi")
    except (ImportError, Exception):
        missing.append("fastapi")

    if missing:
        missing_str = ", ".join(f"'{m}'" for m in missing)
        panel_content = (
            f"[bold red]Error: Missing optional server dependency {missing_str}.[/bold red]\n\n"
            "The Viento Server Gateway requires optional server components that are not currently installed.\n\n"
            '[bold white]To install all server dependencies, run:[/bold white]\n'
            '  [bold cyan]pip install "viento\\[server]"[/bold cyan]\n\n'
            f"[dim]Or install manually:[/dim]\n"
            f"  [cyan]pip install {' '.join(missing)}[/cyan]\n\n"
            "[dim]Note: If running in a local editable git clone, use:[/dim]\n"
            '  [cyan]pip install -e ".\\[server]"[/cyan]'
        )
        console.print(
            Panel(
                panel_content,
                title="[bold red]Missing Server Dependencies[/bold red]",
                border_style="red",
            )
        )
        sys.exit(1)


async def _run_gateway_with_tunnel(
    cfg: Any,
    tunnel_flag: Optional[str],
    auto_install_tunnel: bool,
) -> None:
    """Run Uvicorn server concurrently with Cloudflare Quick Tunnel."""
    import uvicorn

    from viento.server.app import create_app
    from viento.tunnel.banner import print_serve_tunnel_banner
    from viento.tunnel.cloudflare import CloudflareTunnel

    app = create_app(cfg)
    uvicorn_cfg = uvicorn.Config(
        app,
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level,
        ssl_keyfile=cfg.ssl_keyfile,
        ssl_certfile=cfg.ssl_certfile,
    )
    server = uvicorn.Server(uvicorn_cfg)
    server_task = asyncio.create_task(server.serve())

    # Wait until Uvicorn has started listening on the socket
    while not server.started:
        if server_task.done():
            # Server exited prematurely (e.g. port bind error)
            exc = server_task.exception()
            if exc:
                raise exc
            return
        await asyncio.sleep(0.05)

    tunnel_instance: Optional[CloudflareTunnel] = None
    try:
        if tunnel_flag:
            target_host = "127.0.0.1" if cfg.host == "0.0.0.0" else cfg.host
            tunnel_instance = CloudflareTunnel(
                local_port=cfg.port,
                local_host=target_host,
                auto_install=auto_install_tunnel,
            )
            tunnel_info = await tunnel_instance.start()
            _render_startup_banner(cfg, tunnel_url=tunnel_info.url)
            print_serve_tunnel_banner(tunnel_info, cfg)
        else:
            _render_startup_banner(cfg)

        await server_task
    except (KeyboardInterrupt, asyncio.CancelledError):
        server.should_exit = True
    finally:
        if tunnel_instance:
            await tunnel_instance.stop()
        if not server_task.done():
            server.should_exit = True
            try:
                await server_task
            except Exception:
                pass


@click.command("serve")
@click.option(
    "--host",
    "-h",
    default="127.0.0.1",
    show_default=True,
    envvar=["VIENTO_HOST", "HOST"],
    help="Gateway host interface binding (e.g. 127.0.0.1 or 0.0.0.0).",
)
@click.option(
    "--port",
    "-p",
    default=8000,
    type=int,
    show_default=True,
    envvar=["VIENTO_PORT", "PORT"],
    help="Gateway port number.",
)
@click.option(
    "--bootstrap-key",
    default=None,
    envvar="VIENTO_BOOTSTRAP_KEY",
    help="Worker reverse tunnel bootstrap authentication key.",
)
@click.option(
    "--api-key",
    "--master-api-key",
    "master_api_key",
    default=None,
    envvar=["VIENTO_API_KEY", "VIENTO_MASTER_API_KEY"],
    help="Master consumer Bearer API key for REST endpoints (/v1/*).",
)
@click.option(
    "--token-ttl",
    default=3600,
    type=int,
    show_default=True,
    envvar=["VIENTO_TOKEN_TTL_SECONDS", "VIENTO_TOKEN_TTL"],
    help="Ephemeral worker API token TTL in seconds.",
)
@click.option(
    "--worker-timeout",
    "--heartbeat-timeout",
    default=45.0,
    type=float,
    show_default=True,
    envvar=["VIENTO_WORKER_TIMEOUT", "VIENTO_HEARTBEAT_TIMEOUT"],
    help="Worker heartbeat eviction deadline in seconds.",
)
@click.option(
    "--job-timeout",
    default=120.0,
    type=float,
    show_default=True,
    envvar="VIENTO_JOB_TIMEOUT",
    help="Maximum inference request execution timeout in seconds.",
)
@click.option(
    "--cors-origins",
    default="*",
    show_default=True,
    envvar="VIENTO_CORS_ORIGINS",
    help="Allowed CORS origins (comma-separated or '*' for all).",
)
@click.option(
    "--ssl-keyfile",
    default=None,
    type=click.Path(exists=False, dir_okay=False),
    envvar="VIENTO_SSL_KEYFILE",
    help="Path to SSL private key file for HTTPS/WSS encryption.",
)
@click.option(
    "--ssl-certfile",
    default=None,
    type=click.Path(exists=False, dir_okay=False),
    envvar="VIENTO_SSL_CERTFILE",
    help="Path to SSL certificate file for HTTPS/WSS encryption.",
)
@click.option(
    "--log-level",
    default="info",
    type=click.Choice(
        ["critical", "error", "warning", "info", "debug", "trace"], case_sensitive=False
    ),
    show_default=True,
    envvar="VIENTO_LOG_LEVEL",
    help="Server logging verbosity level.",
)
@click.option(
    "--log-json",
    is_flag=True,
    default=False,
    envvar="VIENTO_LOG_JSON",
    help="Output structured JSON logs instead of formatted text.",
)
@click.option(
    "--reload",
    is_flag=True,
    default=False,
    help="Enable auto-reload on code changes (development).",
)
@click.option(
    "--tunnel",
    is_flag=False,
    flag_value="cloudflare",
    default=None,
    help="Launch managed Cloudflare Quick Tunnel (*.trycloudflare.com).",
)
@click.option(
    "--auto-install-tunnel",
    is_flag=True,
    default=False,
    help="Automatically download cloudflared binary if missing.",
)
def serve_command(
    host: str,
    port: int,
    bootstrap_key: Optional[str],
    master_api_key: Optional[str],
    token_ttl: int,
    worker_timeout: float,
    job_timeout: float,
    cors_origins: str,
    ssl_keyfile: Optional[str],
    ssl_certfile: Optional[str],
    log_level: str,
    log_json: bool,
    reload: bool,
    tunnel: Optional[str],
    auto_install_tunnel: bool,
) -> None:
    """Start the Viento Server Gateway and Reverse Tunnel Mesh."""
    # Validate required server dependencies
    _check_server_dependencies()

    # Validate host and port
    if not (1 <= port <= 65535):
        console.print(
            f"[bold red]Error: Invalid port number {port}. Must be between 1 and 65535.[/bold red]"
        )
        sys.exit(1)

    if (ssl_keyfile and not ssl_certfile) or (ssl_certfile and not ssl_keyfile):
        console.print(
            "[bold red]Error: Both --ssl-keyfile and --ssl-certfile must be provided to enable SSL.[/bold red]"
        )
        sys.exit(1)

    if ssl_keyfile and not os.path.exists(ssl_keyfile):
        console.print(f"[bold red]Error: SSL keyfile not found: {ssl_keyfile}[/bold red]")
        sys.exit(1)

    if ssl_certfile and not os.path.exists(ssl_certfile):
        console.print(f"[bold red]Error: SSL certfile not found: {ssl_certfile}[/bold red]")
        sys.exit(1)

    # Auto-generate secure key for public quick tunnel
    # If exposing to the public internet via --tunnel and no master API key is set,
    # generate a cryptographically secure key to prevent unauthenticated internet access.
    if tunnel and not master_api_key and not os.getenv("VIENTO_API_KEY"):
        master_api_key = f"vnt_live_{secrets.token_hex(16)}"

    # Server configuration
    from viento.server.config import ServerConfig

    parsed_cors = (
        [o.strip() for o in cors_origins.split(",") if o.strip()]
        if cors_origins != "*"
        else ["*"]
    )

    cfg = ServerConfig(
        host=host,
        port=port,
        bootstrap_key=bootstrap_key,
        master_api_key=master_api_key,
        token_ttl_seconds=token_ttl,
        worker_timeout=worker_timeout,
        job_timeout=job_timeout,
        cors_origins=parsed_cors,
        log_level=log_level.lower(),
        log_json=log_json,
        ssl_keyfile=ssl_keyfile,
        ssl_certfile=ssl_certfile,
    )

    # Synchronize resolved config to environment variables for uvicorn reloader subprocesses
    os.environ["VIENTO_HOST"] = str(cfg.host)
    os.environ["VIENTO_PORT"] = str(cfg.port)
    if cfg.bootstrap_key:
        os.environ["VIENTO_BOOTSTRAP_KEY"] = cfg.bootstrap_key.get_secret_value()
    if cfg.master_api_key:
        os.environ["VIENTO_API_KEY"] = cfg.master_api_key.get_secret_value()
    os.environ["VIENTO_TOKEN_TTL_SECONDS"] = str(cfg.token_ttl_seconds)
    os.environ["VIENTO_WORKER_TIMEOUT"] = str(cfg.worker_timeout)
    os.environ["VIENTO_JOB_TIMEOUT"] = str(cfg.job_timeout)
    os.environ["VIENTO_CORS_ORIGINS"] = ",".join(cfg.cors_origins)
    os.environ["VIENTO_LOG_LEVEL"] = cfg.log_level
    os.environ["VIENTO_LOG_JSON"] = "true" if cfg.log_json else "false"
    if cfg.ssl_keyfile:
        os.environ["VIENTO_SSL_KEYFILE"] = cfg.ssl_keyfile
    if cfg.ssl_certfile:
        os.environ["VIENTO_SSL_CERTFILE"] = cfg.ssl_certfile

    # Execute server instance
    import uvicorn

    try:
        if reload:
            if tunnel:
                console.print(
                    "[yellow]Notice: Running auto-reload mode with managed tunnel.[/yellow]"
                )
            _render_startup_banner(cfg)
            uvicorn.run(
                "viento.server.app:create_app",
                host=cfg.host,
                port=cfg.port,
                factory=True,
                reload=True,
                log_level=cfg.log_level,
                ssl_keyfile=cfg.ssl_keyfile,
                ssl_certfile=cfg.ssl_certfile,
            )
        else:
            asyncio.run(
                _run_gateway_with_tunnel(
                    cfg,
                    tunnel_flag=tunnel,
                    auto_install_tunnel=auto_install_tunnel,
                )
            )
    except KeyboardInterrupt:
        pass
    finally:
        console.print("[bold green]✔ Viento Server Gateway shut down cleanly.[/bold green]")


@click.command("gateway")
@click.option(
    "--host",
    "-h",
    default="127.0.0.1",
    show_default=True,
    envvar=["VIENTO_HOST", "HOST"],
    help="Gateway host interface binding (e.g. 127.0.0.1 or 0.0.0.0).",
)
@click.option(
    "--port",
    "-p",
    default=8000,
    type=int,
    show_default=True,
    envvar=["VIENTO_PORT", "PORT"],
    help="Gateway port number.",
)
@click.option(
    "--bootstrap-key",
    default=None,
    envvar="VIENTO_BOOTSTRAP_KEY",
    help="Worker reverse tunnel bootstrap authentication key.",
)
@click.option(
    "--api-key",
    "--master-api-key",
    "master_api_key",
    default=None,
    envvar=["VIENTO_API_KEY", "VIENTO_MASTER_API_KEY"],
    help="Master consumer Bearer API key for REST endpoints (/v1/*).",
)
@click.option(
    "--token-ttl",
    default=3600,
    type=int,
    show_default=True,
    envvar=["VIENTO_TOKEN_TTL_SECONDS", "VIENTO_TOKEN_TTL"],
    help="Ephemeral worker API token TTL in seconds.",
)
@click.option(
    "--worker-timeout",
    "--heartbeat-timeout",
    default=45.0,
    type=float,
    show_default=True,
    envvar=["VIENTO_WORKER_TIMEOUT", "VIENTO_HEARTBEAT_TIMEOUT"],
    help="Worker heartbeat eviction deadline in seconds.",
)
@click.option(
    "--job-timeout",
    default=120.0,
    type=float,
    show_default=True,
    envvar="VIENTO_JOB_TIMEOUT",
    help="Maximum inference request execution timeout in seconds.",
)
@click.option(
    "--cors-origins",
    default="*",
    show_default=True,
    envvar="VIENTO_CORS_ORIGINS",
    help="Allowed CORS origins (comma-separated or '*' for all).",
)
@click.option(
    "--ssl-keyfile",
    default=None,
    type=click.Path(exists=False, dir_okay=False),
    envvar="VIENTO_SSL_KEYFILE",
    help="Path to SSL private key file for HTTPS/WSS encryption.",
)
@click.option(
    "--ssl-certfile",
    default=None,
    type=click.Path(exists=False, dir_okay=False),
    envvar="VIENTO_SSL_CERTFILE",
    help="Path to SSL certificate file for HTTPS/WSS encryption.",
)
@click.option(
    "--log-level",
    default="info",
    type=click.Choice(
        ["critical", "error", "warning", "info", "debug", "trace"], case_sensitive=False
    ),
    show_default=True,
    envvar="VIENTO_LOG_LEVEL",
    help="Server logging verbosity level.",
)
@click.option(
    "--log-json",
    is_flag=True,
    default=False,
    envvar="VIENTO_LOG_JSON",
    help="Output structured JSON logs instead of formatted text.",
)
@click.option(
    "--reload",
    is_flag=True,
    default=False,
    help="Enable auto-reload on code changes (development).",
)
@click.option(
    "--tunnel",
    is_flag=False,
    flag_value="cloudflare",
    default=None,
    help="Launch managed Cloudflare Quick Tunnel (*.trycloudflare.com).",
)
@click.option(
    "--auto-install-tunnel",
    is_flag=True,
    default=False,
    help="Automatically download cloudflared binary if missing.",
)
@click.pass_context
def gateway_command(
    ctx: click.Context,
    host: str,
    port: int,
    bootstrap_key: Optional[str],
    master_api_key: Optional[str],
    token_ttl: int,
    worker_timeout: float,
    job_timeout: float,
    cors_origins: str,
    ssl_keyfile: Optional[str],
    ssl_certfile: Optional[str],
    log_level: str,
    log_json: bool,
    reload: bool,
    tunnel: Optional[str],
    auto_install_tunnel: bool,
) -> None:
    """Alias for 'viento serve'."""
    ctx.invoke(
        serve_command,
        host=host,
        port=port,
        bootstrap_key=bootstrap_key,
        master_api_key=master_api_key,
        token_ttl=token_ttl,
        worker_timeout=worker_timeout,
        job_timeout=job_timeout,
        cors_origins=cors_origins,
        ssl_keyfile=ssl_keyfile,
        ssl_certfile=ssl_certfile,
        log_level=log_level,
        log_json=log_json,
        reload=reload,
        tunnel=tunnel,
        auto_install_tunnel=auto_install_tunnel,
    )


def register_server_commands(cli_group: click.Group) -> None:
    """Register 'serve' and 'gateway' commands onto Click CLI group."""
    if "serve" not in cli_group.commands:
        cli_group.add_command(serve_command, "serve")
    if "gateway" not in cli_group.commands:
        cli_group.add_command(gateway_command, "gateway")
