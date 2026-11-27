"""
Cloudflare Quick Tunnel (trycloudflare.com) Subprocess Supervisor.

Manages the lifecycle of an ephemeral Cloudflare Quick Tunnel child process,
parsing the allocated public URL via regex, continuously draining output pipes
to prevent buffer deadlocks, and cleanly terminating the process tree on shutdown.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import platform
import re
import shutil
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TransferSpeedColumn,
)

logger = logging.getLogger("viento.tunnel")
console = Console()

TRYCLOUDFLARE_REGEX = re.compile(r"https://([a-zA-Z0-9-]+)\.trycloudflare\.com")

_active_tunnels: Set[CloudflareTunnel] = set()


def _cleanup_all_active_tunnels() -> None:
    """atexit hook to guarantee zero orphaned child processes remain on Python exit."""
    for tunnel in list(_active_tunnels):
        try:
            tunnel.stop_sync()
        except Exception as exc:
            logger.debug("Error during atexit tunnel cleanup: %s", exc)


atexit.register(_cleanup_all_active_tunnels)


@dataclass
class TunnelInfo:
    """Details of an active Cloudflare Quick Tunnel."""

    url: str  # https://<subdomain>.trycloudflare.com
    ws_url: str  # wss://<subdomain>.trycloudflare.com/ws/runtime
    openai_url: str  # https://<subdomain>.trycloudflare.com/v1
    local_url: str  # http://127.0.0.1:<port>
    process_pid: int  # cloudflared subprocess PID
    subdomain: str  # <subdomain>


def get_cloudflared_download_info() -> Tuple[str, str, bool]:
    """
    Return (download_url, binary_filename, is_archive) for current OS and architecture.

    Returns:
        Tuple of (direct download URL, target binary filename, is_tar_gz_archive).
    """
    system = platform.system().lower()
    machine = platform.machine().lower()

    if system == "windows":
        filename = "cloudflared.exe"
        if "64" in machine:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
        else:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-386.exe"
        return url, filename, False
    elif system == "darwin":
        filename = "cloudflared"
        if machine in ("arm64", "aarch64"):
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64.tgz"
        else:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-amd64.tgz"
        return url, filename, True
    elif system == "linux":
        filename = "cloudflared"
        if machine in ("arm64", "aarch64"):
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64"
        elif "arm" in machine:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm"
        else:
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        return url, filename, False
    else:
        raise RuntimeError(f"Unsupported operating system: {system}")


def find_cloudflared_binary() -> Optional[Path]:
    """Discover cloudflared binary in PATH or ~/.viento/bin/."""
    # 1. System PATH
    found_in_path = shutil.which("cloudflared")
    if found_in_path and Path(found_in_path).is_file():
        return Path(found_in_path)

    # 2. Local Viento bin directory
    viento_bin = Path.home() / ".viento" / "bin"
    candidate = viento_bin / ("cloudflared.exe" if sys.platform == "win32" else "cloudflared")
    if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
        return candidate

    return None


def download_cloudflared(dest_dir: Optional[Path] = None) -> Path:
    """Download official cloudflared standalone binary with Rich progress bar."""
    target_dir = dest_dir or (Path.home() / ".viento" / "bin")
    target_dir.mkdir(parents=True, exist_ok=True)

    url, final_name, is_archive = get_cloudflared_download_info()
    dest_path = target_dir / final_name
    temp_download = target_dir / f"{final_name}.download"

    console.print(
        f"[bold cyan]Downloading Cloudflare Tunnel binary from:[/bold cyan]\n[dim]{url}[/dim]"
    )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        console=console,
    )

    with progress:
        task_id = progress.add_task("Downloading cloudflared", total=None)
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                total = int(response.headers.get("Content-Length", 0))
                progress.update(task_id, total=total or None)
                with open(temp_download, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        f.write(chunk)
                        progress.update(task_id, advance=len(chunk))

    if is_archive:
        # Extract tar.gz for macOS
        with tarfile.open(temp_download, "r:gz") as tar:
            tar.extract(final_name, path=target_dir)
        temp_download.unlink(missing_ok=True)
    else:
        if dest_path.exists():
            dest_path.unlink()
        temp_download.replace(dest_path)

    if sys.platform != "win32":
        dest_path.chmod(0o755)

    console.print(
        f"[bold green]✔ Successfully installed cloudflared to:[/bold green] [yellow]{dest_path}[/yellow]"
    )
    return dest_path


def ensure_cloudflared(auto_install: bool = False) -> Path:
    """
    Ensure cloudflared is present, prompting interactive users or auto-installing if requested.

    Args:
        auto_install: If True, automatically download without interactive prompt.

    Returns:
        Path to executable cloudflared binary.

    Raises:
        FileNotFoundError: If binary is missing in non-interactive environment without auto_install.
    """
    binary = find_cloudflared_binary()
    if binary:
        return binary

    is_interactive = sys.stdin.isatty() and not auto_install
    if is_interactive:
        console.print(
            Panel(
                "[bold yellow]Cloudflare Tunnel binary ('cloudflared') not found.[/bold yellow]\n\n"
                "Cloudflare Quick Tunnels require the lightweight standalone `cloudflared` binary.\n"
                "Viento can automatically download and configure it in `~/.viento/bin/`.\n\n"
                "[dim]Alternative manual installs:[/dim]\n"
                "  • Windows: [white]winget install --id Cloudflare.cloudflared[/white]\n"
                "  • macOS:   [white]brew install cloudflared[/white]\n"
                "  • Linux:   [white]sudo apt-get install cloudflared[/white]",
                title="Tunnel Binary Missing",
                border_style="yellow",
            )
        )
        try:
            confirm = (
                console.input(
                    "[bold cyan]Download and install cloudflared now? [Y/n]: [/bold cyan]"
                )
                .strip()
                .lower()
            )
        except Exception:
            confirm = "n"
        if confirm in ("", "y", "yes"):
            return download_cloudflared()
    elif auto_install or os.getenv("VIENTO_AUTO_INSTALL_TUNNEL") in ("1", "true"):
        return download_cloudflared()

    console.print(
        Panel(
            "[bold red]Error: cloudflared binary is required for --tunnel mode.[/bold red]\n\n"
            "Please install cloudflared or pass --auto-install-tunnel to enable automatic setup.\n"
            "Install commands:\n"
            "  Windows: winget install --id Cloudflare.cloudflared\n"
            "  macOS:   brew install cloudflared\n"
            "  Linux:   sudo apt-get install cloudflared",
            title="Setup Required",
            border_style="red",
        )
    )
    raise FileNotFoundError("cloudflared binary is required for --tunnel mode")


class CloudflareTunnel:
    """
    Manages the cloudflared subprocess lifecycle and ephemeral TryCloudflare domain extraction.
    """

    def __init__(
        self,
        local_port: int,
        local_host: str = "127.0.0.1",
        binary_path: Optional[Union[str, Path]] = None,
        timeout: float = 30.0,
        auto_install: bool = False,
    ):
        self.local_port = local_port
        self.local_host = local_host
        self.binary_path = Path(binary_path) if binary_path else None
        self.timeout = timeout
        self.auto_install = auto_install
        self.process: Optional[asyncio.subprocess.Process] = None
        self.tunnel_info: Optional[TunnelInfo] = None
        self._drain_task: Optional[asyncio.Task] = None
        self._recent_logs: List[str] = []

    async def start(self) -> TunnelInfo:
        """
        Start the cloudflared subprocess and wait for the trycloudflare.com URL.

        Returns:
            TunnelInfo with public endpoints.

        Raises:
            RuntimeError: If subprocess fails to emit URL or terminates prematurely.
        """
        if self.binary_path is None:
            self.binary_path = ensure_cloudflared(auto_install=self.auto_install)

        local_target = f"http://{self.local_host}:{self.local_port}"
        cmd = [str(self.binary_path), "tunnel", "--url", local_target]

        kwargs: Dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.STDOUT,
        }
        if sys.platform != "win32":
            kwargs["preexec_fn"] = os.setsid
        else:
            import subprocess

            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        self.process = await asyncio.create_subprocess_exec(*cmd, **kwargs)
        _active_tunnels.add(self)

        start_time = time.monotonic()
        matched_url: Optional[str] = None
        matched_subdomain: Optional[str] = None

        while time.monotonic() - start_time < self.timeout:
            if self.process.returncode is not None:
                break

            if not self.process.stdout:
                break

            try:
                line_bytes = await asyncio.wait_for(
                    self.process.stdout.readline(),
                    timeout=max(0.5, self.timeout - (time.monotonic() - start_time)),
                )
            except asyncio.TimeoutError:
                continue

            if not line_bytes:
                break

            line = line_bytes.decode("utf-8", errors="replace").strip()
            self._recent_logs.append(line)

            match = TRYCLOUDFLARE_REGEX.search(line)
            if match:
                matched_url = match.group(0)
                matched_subdomain = match.group(1)
                break

        if not matched_url or not matched_subdomain:
            await self.stop()
            recent_text = "\n".join(self._recent_logs[-15:])
            raise RuntimeError(
                f"Failed to obtain Cloudflare Quick Tunnel URL within {self.timeout}s.\n"
                f"Process output:\n{recent_text}"
            )

        self.tunnel_info = TunnelInfo(
            url=matched_url,
            ws_url=f"wss://{matched_subdomain}.trycloudflare.com/ws/runtime",
            openai_url=f"{matched_url}/v1",
            local_url=local_target,
            process_pid=self.process.pid,
            subdomain=matched_subdomain,
        )

        # Background task to drain remaining stdout so cloudflared never hangs on full OS pipe
        self._drain_task = asyncio.create_task(self._drain_stdout())
        return self.tunnel_info

    async def _drain_stdout(self) -> None:
        """Continuously drain subprocess stdout so cloudflared never hangs on full pipe."""
        try:
            while self.process and self.process.stdout and not self.process.stdout.at_eof():
                line = await self.process.stdout.readline()
                if not line:
                    break
        except (asyncio.CancelledError, Exception):
            pass

    async def stop(self) -> None:
        """Asynchronously terminate the tunnel subprocess and all child processes."""
        if self._drain_task:
            if not self._drain_task.done():
                self._drain_task.cancel()
                try:
                    await self._drain_task
                except (asyncio.CancelledError, Exception):
                    pass
            self._drain_task = None

        _active_tunnels.discard(self)

        if not self.process:
            return

        pid = self.process.pid
        proc = self.process
        self.process = None

        if proc.returncode is not None:
            return

        try:
            import psutil

            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            parent.terminate()
            _, alive = psutil.wait_procs(children + [parent], timeout=2.0)
            for p in alive:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
        except Exception:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def stop_sync(self) -> None:
        """Synchronous process termination for atexit fallback."""
        if not self.process:
            return
        pid = self.process.pid
        self.process = None
        try:
            import psutil

            parent = psutil.Process(pid)
            for child in parent.children(recursive=True):
                try:
                    child.kill()
                except Exception:
                    pass
            parent.kill()
        except Exception:
            pass

    async def __aenter__(self) -> TunnelInfo:
        return await self.start()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.stop()
